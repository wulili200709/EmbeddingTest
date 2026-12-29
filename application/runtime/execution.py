"""Execution-oriented RuntimeController helpers."""

from __future__ import annotations

import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Event

from domain import aggregate_runtime_outcome, recipe_name_from_path
from common.localization_methods import SHAPE_METHODS, SUPPORTED_LOC_METHODS, is_template_match_miss
from common.algorithm_codes import learning_backbone_storage_code
from common.camera_roles import configured_camera_roles, camera_index_for_role
from services import lens_correction

from .capture_policy import normalize_capture_retention_policy
from .capture_channels import (
    channels_for_roles,
    light_output_index,
    physical_connected_roles,
    required_runtime_roles,
    shared_camera_channels,
)
from .preview_frame import RuntimePreviewFrame, build_runtime_preview_frame, export_runtime_preview_frame

_MIN_RUNTIME_CAPTURE_FREE_BYTES = 1 * 1024 * 1024 * 1024
_DATE_DIRECTORY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_INVALID_PATH_SEGMENT_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _recipe_path_for_role(runtime, role: str) -> str:
    getter = getattr(runtime._session, "shape_recipe_path_for_role", None)
    if callable(getter):
        try:
            return str(getter(role) or "")
        except Exception:
            return str(getattr(runtime._session, "shape_recipe_path", "") or "")
    return str(getattr(runtime._session, "shape_recipe_path", "") or "")


def _recipe_name_for_roles(runtime, roles) -> str:
    role_list = [str(role).strip() for role in roles if str(role).strip()]
    for role in role_list:
        path = _recipe_path_for_role(runtime, role)
        if path:
            return recipe_name_from_path(path)
    return recipe_name_from_path(str(getattr(runtime._session, "shape_recipe_path", "") or ""))


def _outcome_roles(outcome) -> tuple[str, ...]:
    camera_outcomes = getattr(outcome, "camera_outcomes", None)
    if not isinstance(camera_outcomes, dict):
        return ()
    roles = [
        str(role).strip()
        for role in camera_outcomes.keys()
        if str(role).strip()
    ]
    return tuple(sorted(set(roles)))


def _capture_export_roles(outcome, preview_frames: dict[str, object]) -> tuple[str, ...]:
    roles = set(_outcome_roles(outcome))
    if not roles:
        roles = {
            str(role).strip()
            for role, frame in dict(preview_frames or {}).items()
            if str(role).strip() and isinstance(frame, RuntimePreviewFrame)
        }
    return tuple(sorted(roles))


def _should_export_captures(runtime, final_result: str) -> bool:
    policy = normalize_capture_retention_policy(runtime._capture_retention_policy)
    return policy == "all" or str(final_result or "").strip().upper() == "NG"


def _capture_root_directory(runtime) -> Path:
    configured_dir = str(getattr(runtime, "_runtime_capture_dir", "") or "").strip()
    if configured_dir:
        return Path(configured_dir)
    product_dir = str(getattr(runtime._session, "product_dir", "") or "").strip()
    if product_dir:
        return Path(product_dir) / "runtime_capture"
    return Path(os.path.abspath(".")) / "runtime_capture"


def _sanitize_path_segment(text: str, *, default: str) -> str:
    sanitized = _INVALID_PATH_SEGMENT_CHARS_RE.sub("_", str(text or "").strip())
    sanitized = sanitized.strip(" .")
    return sanitized or default


def _capture_directory(runtime, target_dt: datetime | None = None) -> str:
    timestamp = target_dt or datetime.now()
    root_dir = _capture_root_directory(runtime)
    product_name = _sanitize_path_segment(
        str(getattr(runtime._session, "current_product", "") or ""),
        default="Default",
    )
    return str(root_dir / timestamp.strftime("%Y-%m-%d") / product_name)


def _disk_usage_anchor(path: Path) -> Path:
    current = Path(path)
    while not current.exists():
        parent = current.parent
        if parent == current:
            return Path(os.path.abspath("."))
        current = parent
    return current


def _log_capture_storage_event(runtime, message: str) -> None:
    try:
        runtime.logAppended.emit(f"[runtime-capture] {message}")
    except Exception:
        pass


def _ensure_capture_free_space(runtime, target_dir: str | Path) -> None:
    root_dir = _capture_root_directory(runtime)
    root_dir.mkdir(parents=True, exist_ok=True)
    target_date_dir_name = Path(target_dir).parent.name
    while shutil.disk_usage(str(_disk_usage_anchor(root_dir))).free < _MIN_RUNTIME_CAPTURE_FREE_BYTES:
        candidates = sorted(
            (
                path
                for path in root_dir.iterdir()
                if path.is_dir()
                and _DATE_DIRECTORY_RE.match(path.name)
                and path.name != target_date_dir_name
            ),
            key=lambda path: path.name,
        )
        if not candidates:
            free_bytes = shutil.disk_usage(str(_disk_usage_anchor(root_dir))).free
            raise RuntimeError(
                "runtime capture disk space below 1 GB and no older date folders can be removed "
                f"(root={root_dir}, free={free_bytes})"
            )
        oldest_dir = candidates[0]
        shutil.rmtree(oldest_dir)
        _log_capture_storage_event(runtime, f"deleted old capture folder: {oldest_dir}")


def _ensure_capture_free_space_for_root(runtime, target_dir: str | Path, *, root_dir: str | Path) -> None:
    target_root = Path(root_dir)
    target_root.mkdir(parents=True, exist_ok=True)
    target_date_dir_name = Path(target_dir).parent.name
    while shutil.disk_usage(str(_disk_usage_anchor(target_root))).free < _MIN_RUNTIME_CAPTURE_FREE_BYTES:
        candidates = sorted(
            (
                path
                for path in target_root.iterdir()
                if path.is_dir()
                and _DATE_DIRECTORY_RE.match(path.name)
                and path.name != target_date_dir_name
            ),
            key=lambda path: path.name,
        )
        if not candidates:
            free_bytes = shutil.disk_usage(str(_disk_usage_anchor(target_root))).free
            raise RuntimeError(
                "runtime capture disk space below 1 GB and no older date folders can be removed "
                f"(root={target_root}, free={free_bytes})"
            )
        oldest_dir = candidates[0]
        shutil.rmtree(oldest_dir)
        _log_capture_storage_event(runtime, f"deleted old capture folder: {oldest_dir}")


def _record_path_for_service(record_service) -> str:
    if record_service is None:
        return ""
    try:
        return str(record_service.writer.file_path_for_date())
    except Exception:
        return ""


def _write_release_log_sync(
    runtime,
    release_log_service,
    *,
    product_name: str,
    recipe_name: str,
    event_type: str,
    result: str,
    message: str,
    runtime_state: str,
) -> None:
    if release_log_service is None:
        return
    try:
        release_log_service.write_event(
            product_name=product_name,
            recipe_name=recipe_name,
            event_type=event_type,
            result=result,
            message=message,
            runtime_state=runtime_state,
        )
    except Exception as exc:
        runtime.logAppended.emit(f"[release] failed to write release log: {exc}")


def _write_runtime_record_sync(runtime, record_service, runtime_result, *, lock_on_ng: bool) -> None:
    runtime_results_store = getattr(runtime, "_runtime_results_store", None)
    if record_service is None and runtime_results_store is None:
        return
    if record_service is not None:
        try:
            camera_results = {role: item.result for role, item in runtime_result.camera_results.items() if item is not None}
            record_service.write_product_result(
                product_name=runtime_result.product_name,
                recipe_name=runtime_result.recipe_name,
                final_result=runtime_result.final_result,
                camera1_result=camera_results.get("cam1", ""),
                camera2_result=camera_results.get("cam2", ""),
                camera3_result=camera_results.get("cam3", ""),
                camera4_result=camera_results.get("cam4", ""),
                duration_ms=runtime_result.duration_ms,
                is_error=runtime_result.is_system_error,
                error_message=runtime_result.error_message,
                lock_required=(runtime_result.final_result == "NG" and lock_on_ng),
                release_required=(runtime_result.final_result == "NG" and lock_on_ng),
                release_result="pending" if runtime_result.final_result == "NG" and lock_on_ng else "",
                extra_fields=runtime_result.to_record_extra_fields(),
            )
        except Exception as exc:
            runtime.logAppended.emit(f"[runtime] failed to write CSV runtime record: {exc}")
    if runtime_results_store is not None:
        try:
            runtime_results_store.write_runtime_result(runtime_result)
        except Exception as exc:
            runtime.logAppended.emit(f"[runtime] failed to write database runtime record: {exc}")


def _export_runtime_captures_sync(
    runtime,
    *,
    task_id: str,
    preview_frames: dict[str, object],
    roles: tuple[str, ...],
    capture_dir: str,
    capture_root_dir: str,
    stamp: str,
) -> None:
    retained_capture_paths: dict[str, str] = {}
    exported_frames: dict[str, RuntimePreviewFrame] = {}
    for role in roles:
        source = preview_frames.get(role)
        if not isinstance(source, RuntimePreviewFrame):
            continue
        try:
            _ensure_capture_free_space_for_root(runtime, capture_dir, root_dir=capture_root_dir)
            exported_frame = export_runtime_preview_frame(source, capture_dir, stamp=stamp)
        except Exception as exc:
            runtime.logAppended.emit(f"[runtime-capture] failed to export {role}: {exc}")
            continue
        retained_capture_paths[role] = exported_frame.source_path
        exported_frames[role] = exported_frame

    if not retained_capture_paths:
        return

    with runtime._frame_lock:
        current_result = getattr(runtime, "_last_runtime_result", None)
        if current_result is None or str(getattr(current_result, "task_id", "") or "") != str(task_id or ""):
            return
        runtime._last_capture_paths = dict(retained_capture_paths)
        for role, exported_frame in exported_frames.items():
            runtime._last_preview_frames[role] = exported_frame
            camera_result = current_result.camera_results.get(role)
            if camera_result is not None:
                camera_result.image_path = exported_frame.source_path


def _finalize_trigger_outcome(
    runtime,
    outcome,
    release_status_before,
    *,
    active_roles=None,
) -> None:
    trigger_id = str(
        getattr(getattr(runtime, "_last_runtime_result", None), "task_id", "") or ""
    )
    current_preview_frames = dict(runtime._last_preview_frames)
    current_roles = _capture_export_roles(outcome, current_preview_frames)
    result_roles = configured_camera_roles(active_roles or [])
    if not result_roles:
        result_roles = list(_outcome_roles(outcome)) or required_runtime_roles(runtime)
    item_results_by_camera = {
        str(role): list(rows or [])
        for role, rows in dict(runtime._last_item_results_by_camera).items()
    }
    runtime._last_record_path = _record_path_for_service(runtime._record_service)
    runtime._last_capture_paths = {}
    runtime._last_runtime_result = aggregate_runtime_outcome(
        product_name=runtime._session.current_product,
        recipe_name=_recipe_name_for_roles(runtime, result_roles),
        items=runtime._runtime_context.inspection_items,
        active_roles=result_roles,
        camera_outcomes=outcome.camera_outcomes,
        final_result=outcome.final_result,
        duration_ms=outcome.duration_ms,
        error_message=outcome.error_message,
        capture_paths={},
        item_results_by_camera=item_results_by_camera,
    )
    detail_text = runtime._last_runtime_result.summary_text()

    runtime.recordPathChanged.emit(runtime._last_record_path or "-")
    interrupted = outcome.final_result == "INTERRUPTED"
    if interrupted:
        # Keep the actual measurements in the record, not on the operator display.
        detail_text = outcome.error_message
    runtime.triggerResultReady.emit(outcome.final_result, detail_text)
    runtime.logAppended.emit(
        _trigger_summary_message(
            trigger_id=trigger_id,
            outcome=outcome,
            roles=result_roles,
            preview_frames=current_preview_frames,
        )
    )
    runtime.logAppended.emit(f"[runtime] result={outcome.final_result} detail={detail_text}")
    runtime._update_status(detail_text or f"result={outcome.final_result}")

    # Publish the frame only after final item statuses have reached the UI. The
    # preview renderer can then color the ROI overlays correctly in one pass.
    if not interrupted:
        for role in current_roles:
            source = current_preview_frames.get(role)
            runtime.previewUpdated.emit(role, source if source is not None else "")

    should_export_captures = _should_export_captures(runtime, outcome.final_result)
    if should_export_captures:
        capture_dt = datetime.now()
        runtime._submit_persistence_task(
            _export_runtime_captures_sync,
            runtime,
            task_id=runtime._last_runtime_result.task_id,
            preview_frames=current_preview_frames,
            roles=current_roles,
            capture_dir=_capture_directory(runtime, capture_dt),
            capture_root_dir=str(_capture_root_directory(runtime)),
            stamp=capture_dt.strftime("%Y%m%d_%H%M%S_%f"),
            description=f"capture export {runtime._last_runtime_result.task_id}",
        )

    runtime._write_runtime_record(runtime._last_runtime_result)

    if (
        release_status_before is not None
        and release_status_before.has_pending_release
        and outcome.final_result != "PRECHECK_FAILED"
    ):
        runtime._write_release_log(
            event_type="release_consumed",
            result="consumed",
            message=f"release consumed when valid inspection started, result={outcome.final_result}",
        )
    if outcome.final_result == "NG" and runtime._lock_on_ng:
        runtime._write_release_log(
            event_type="ng_lock",
            result="locked",
            message=detail_text,
        )
    elif interrupted:
        runtime._write_release_log(
            event_type="park_interrupted",
            result="stopped",
            message=outcome.error_message,
        )
    elif outcome.error_message and runtime._lock_on_ng:
        runtime._write_release_log(
            event_type="runtime_error_lock",
            result="locked",
            message=outcome.error_message,
        )


def _trigger_summary_message(
    *,
    trigger_id: str,
    outcome,
    roles,
    preview_frames: dict[str, object],
) -> str:
    channel_parts: list[str] = []
    camera_outcomes = dict(getattr(outcome, "camera_outcomes", {}) or {})
    for role in configured_camera_roles(roles or []):
        frame = preview_frames.get(role)
        camera_outcome = camera_outcomes.get(role)
        result = str(getattr(camera_outcome, "result", "") or "-").strip()
        physical_role = str(getattr(frame, "physical_role", "") or role).strip()
        serial = str(getattr(frame, "camera_serial", "") or "-").strip()
        frame_number = int(getattr(frame, "frame_number", 0) or 0)
        channel_parts.append(
            f"{role}:{result}/physical={physical_role}/serial={serial}/frame={frame_number}"
        )
    error_text = str(getattr(outcome, "error_message", "") or "").strip()
    error_part = f" error={error_text!r}" if error_text else ""
    return (
        f"[trigger-summary] trigger={str(trigger_id or '-').strip()} "
        f"result={str(getattr(outcome, 'final_result', '') or '-').strip()} "
        f"duration_ms={int(getattr(outcome, 'duration_ms', 0) or 0)} "
        f"channels={','.join(channel_parts) or '-'}{error_part}"
    )


def _precheck(runtime):
    return _precheck_for_roles(runtime, required_runtime_roles(runtime))


def _enabled_items_for_roles(runtime, active_roles: set[str]) -> list[object]:
    return [
        item
        for item in runtime._runtime_context.inspection_items
        if item.enabled and item.camera_id in active_roles
    ]


def _enabled_item_roles(runtime, active_roles: set[str]) -> set[str]:
    return {
        str(item.camera_id or "").strip()
        for item in _enabled_items_for_roles(runtime, active_roles)
        if str(item.camera_id or "").strip()
    }


def _capture_channels_with_enabled_items(runtime, channels: list[dict]) -> list[dict]:
    channel_roles = {
        str(channel.get("role", "")).strip()
        for channel in channels
        if str(channel.get("role", "")).strip()
    }
    item_roles = _enabled_item_roles(runtime, channel_roles)
    return [
        channel
        for channel in channels
        if str(channel.get("role", "")).strip() in item_roles
    ]


def _runtime_item_algorithm(runtime, item) -> str:
    resolver = getattr(runtime._algo, "resolve_item_algorithm", None)
    if callable(resolver):
        return resolver(item)
    return runtime._algo.resolve_tool_algorithm(item.algorithm_code, item.camera_id)


def _runtime_item_model_key(item) -> str:
    return str(getattr(item, "effective_model_key", item.model_key))


def _validate_runtime_model_bindings(runtime, enabled_items: list[object]) -> tuple[bool, str]:
    """References must be usable before acquiring production images."""
    seen_models: dict[str, str] = {}
    for item in enabled_items:
        source = str(getattr(item, "model_source", "independent"))
        if source not in {"group", "library"}:
            continue
        name = str(getattr(item, "display_name", "") or item.roi_label or item.item_id)
        try:
            key = _runtime_item_model_key(item)
            algorithm = _runtime_item_algorithm(runtime, item)
            if key in seen_models:
                if seen_models[key] != algorithm:
                    raise ValueError("shared model group contains incompatible algorithms")
                continue
            seen_models[key] = algorithm
            descriptor = getattr(runtime._algo, "describe_model_binding", None)
            if not callable(descriptor):
                raise RuntimeError("shared model validation service is unavailable")
            binding = descriptor(item, runtime._session.product_dir)
            if not binding.get("ready", False):
                raise RuntimeError(binding.get("message") or "shared model is unavailable")
        except Exception as exc:
            return False, f"{name}: {exc}"
    return True, ""


def _warm_runtime_models(runtime, enabled_items: list[object]) -> None:
    product_dir = str(getattr(getattr(runtime, "_session", None), "product_dir", "") or "")
    for role in sorted({str(item.camera_id) for item in enabled_items}):
        lens_correction.warmup(product_dir, role)
        if lens_correction.active_signature(product_dir, role) != "raw":
            from shape.core import locator as shape_locator
            from ncc import locator as ncc_locator
            method = runtime._runtime_context.loc_method_for_role(role)
            if method in SHAPE_METHODS:
                if not shape_locator.recipe_is_ready(product_dir, role, method):
                    raise lens_correction.LensCorrectionError(f"{role}: create the Shape template for this calibration first")
                recipe = shape_locator.load_recipe_for_product(product_dir, role, method)
                lens_correction.validate_prepared_path(recipe.reference_image, product_dir, role)
            elif method == "ncc" and not ncc_locator.model_is_ready(product_dir, role):
                raise lens_correction.LensCorrectionError(f"{role}: create the NCC template for this calibration first")
    learning_items = [
        item
        for item in enabled_items
        if runtime._algo.is_learning_tool(item.algorithm_code)
    ]
    if learning_items:
        learning_groups: dict[str, list[object]] = {}
        for item in learning_items:
            algorithm = _runtime_item_algorithm(runtime, item)
            if str(algorithm or "").strip():
                learning_groups.setdefault(algorithm, []).append(item)
        for algorithm, group in learning_groups.items():
            seen_keys: set[str] = set()
            for item in group:
                try:
                    key = _runtime_item_model_key(item)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    runtime._runtime_context.load_embedding_model(
                        algorithm,
                        model_key=key,
                    )
                except Exception:
                    if getattr(item, "model_source", "independent") in {"group", "library"}:
                        raise
            if getattr(runtime._algo, "is_yolo_algorithm", lambda _code: False)(algorithm):
                continue
            try:
                runtime._algo.get_feat_net(algorithm)
            except Exception:
                if any(getattr(item, "model_source", "independent") in {"group", "library"} for item in group):
                    raise

    traditional_items = [
        item
        for item in enabled_items
        if runtime._algo.is_traditional_tool(item.algorithm_code)
    ]
    for item in traditional_items:
        try:
            algorithm = _runtime_item_algorithm(runtime, item)
            runtime._algo.get_traditional_model_dict(algorithm, model_key=_runtime_item_model_key(item))
        except Exception:
            if getattr(item, "model_source", "independent") in {"group", "library"}:
                raise


def _unsupported_localization_roles(runtime, roles) -> list[str]:
    method_getter = getattr(runtime._runtime_context, "loc_method_for_role", None)
    unsupported_roles: list[str] = []
    for role in configured_camera_roles(roles or []):
        method = (
            method_getter(role)
            if callable(method_getter)
            else getattr(runtime._runtime_context, "loc_method", "")
        )
        if str(method or "").strip().lower() not in SUPPORTED_LOC_METHODS:
            unsupported_roles.append(role)
    return unsupported_roles


def _precheck_for_capture_channels(runtime, channels: list[dict]) -> tuple[bool, str]:
    from . import controller as runtime_controller_module

    if runtime._frame_grab_service is None or not runtime._frame_grab_service.roles():
        return False, "camera not connected"

    if not channels:
        return False, "capture channel is not enabled"

    active_roles = {
        str(channel.get("role", "")).strip()
        for channel in channels
        if str(channel.get("role", "")).strip()
    }
    if not active_roles:
        return False, "capture channel is not enabled"

    connected_physical_roles = set(physical_connected_roles(runtime))
    missing_physical_roles = sorted(
        {
            str(channel.get("physical_role", "")).strip()
            for channel in channels
            if str(channel.get("physical_role", "")).strip() not in connected_physical_roles
        }
    )
    if missing_physical_roles:
        return False, "required cameras are not connected: " + ", ".join(missing_physical_roles)

    enabled_items = _enabled_items_for_roles(runtime, active_roles)
    enabled_item_roles = {
        str(item.camera_id or "").strip()
        for item in enabled_items
        if str(item.camera_id or "").strip()
    }
    roles_without_items = sorted(active_roles - enabled_item_roles)
    if roles_without_items:
        return False, "please enable at least one inspection tool for " + ", ".join(roles_without_items)

    unsupported_roles = _unsupported_localization_roles(runtime, active_roles)
    if unsupported_roles:
        return (
            False,
            "runtime currently only supports shape/NCC localization for "
            + ", ".join(unsupported_roles),
        )
    models_ready, model_message = _validate_runtime_model_bindings(runtime, enabled_items)
    if not models_ready:
        return False, model_message
    try:
        _warm_runtime_models(runtime, enabled_items)
    except Exception as exc:
        return False, f"model preparation failed: {exc}"

    if runtime_controller_module.frame_to_bgr_image is None:
        return False, "camera frame conversion service is unavailable"
    return True, ""


def _channel_float(channel: dict, key: str, default: float) -> float:
    try:
        return float(channel.get(key, default))
    except Exception:
        return float(default)


def _channel_int(channel: dict, key: str, default: int) -> int:
    try:
        return max(0, int(float(channel.get(key, default))))
    except Exception:
        return int(default)


def _apply_capture_channel_camera_settings(runtime, channel: dict) -> str:
    from . import controller as runtime_controller_module

    if runtime._frame_grab_service is None or runtime_controller_module.HikCameraSettings is None:
        return "unavailable"
    physical_role = str(channel.get("physical_role", "")).strip()
    if not physical_role:
        return "unavailable"
    device = runtime._frame_grab_service.get_device(physical_role)
    serial = str(getattr(device, "serial_number", "") or "").strip()
    payload = runtime._camera_settings_store.load_for_role(physical_role, serial=serial) or {}
    payload = dict(payload)
    payload["exposure_time_us"] = _channel_float(channel, "exposure_time_us", 5000.0)
    payload["gain"] = _channel_float(channel, "gain", 0.0)
    settings = runtime_controller_module.HikCameraSettings(
        **runtime_controller_module.hik_settings_kwargs_from_mapping(
            payload,
            default_trigger_mode="software",
            force_trigger_mode="software",
        )
    )
    if channel.get("shared_camera"):
        prepare = getattr(device, "prepare_software_capture", None)
        if callable(prepare):
            return "reused" if prepare(settings) else "configured"
    device.apply_settings(settings)
    return "configured"


def run_stationary_camera(runtime, role, panel, epoch):
    """Inspect one logical channel at rest, outside the production scheduler."""
    from .manual_preview import ManualPreview
    from services.inspection_runtime import CameraInspectionOutcome

    def check():
        panel.check_camera_debug(epoch)

    label = f"单路调试 {role.upper()}"
    try:
        check()
        runtime._sync_camera_settings_store_path()
        runtime._reload_runtime_context()
        preview = ManualPreview(runtime)
        channel = preview.plan.channel_for_role(role)
        if not channel or role not in runtime._required_roles():
            raise RuntimeError("当前产品未启用该通道")
        ok, reason = _precheck_for_capture_channels(runtime, [channel.to_mapping()])
        if not ok:
            raise RuntimeError(reason)
        check()
        pending = runtime._build_pending_runtime_result(status="PENDING")
        runtime._last_runtime_result = pending
        runtime._last_preview_frames = {}
        runtime._last_item_results_by_camera = {}
        runtime._last_capture_paths = {}
        runtime.previewCycleStarted.emit(role, pending.task_id)
        runtime.triggerResultReady.emit("INSPECTING", label)
        runtime._update_status(f"{label}，当前位置拍照，不移动双轴")
        started = time.perf_counter()
        try:
            check()
            preview.turn_on(channel)
            while (remaining := preview.stable_at - time.monotonic()) > 0:
                runtime._axis_stop_requested.wait(min(remaining, 0.02))
                check()
            check()
            frame = preview.grab(channel)
        finally:
            preview.release()
        captured = time.perf_counter()
        check()
        try:
            result = runtime._inspect_frame(role, frame, physical_role=channel.physical_role)
        except RuntimeError as exc:
            if not is_template_match_miss(exc):
                raise
            result = CameraInspectionOutcome(role=role, result="NG", message=str(exc))
        check()
        # Display only the requested channel. Never submit a part verdict,
        # consume an NG release, switch tower lamps or write a production record.
        runtime._last_runtime_result = aggregate_runtime_outcome(
            product_name=pending.product_name, recipe_name=pending.recipe_name,
            items=runtime._runtime_context.inspection_items, active_roles=[role],
            camera_outcomes={role: replace(result, capture_ms=(captured - started) * 1000)},
            final_result="DEBUG", duration_ms=round((time.perf_counter() - started) * 1000),
            item_results_by_camera=runtime._last_item_results_by_camera,
        )
        detail = f"{label} · {result.result}  {result.message}".strip()
        runtime.triggerResultReady.emit(f"{label} · {result.result}", detail)
        runtime._update_status(detail)
        runtime.previewUpdated.emit(role, runtime._last_preview_frames.get(role, ""))
        runtime.logAppended.emit(f"[双轴] {detail}")
    except Exception as exc:
        detail = f"{label}未完成，{exc}"
        runtime.logAppended.emit(f"[双轴] {detail}")
        runtime.triggerResultReady.emit("ERROR", detail)
        runtime.statusMessageChanged.emit(detail)


class _ChannelInspections:
    """One frame in flight per trigger. Only the trigger thread owns outputs and axes."""

    def __init__(self, runtime, motion, sequence):
        self.runtime = runtime
        self.motion = motion
        self.sequence = sequence
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="channel-inspect")
        self.pending = None
        self.outcomes = {}

    def _inspect(self, role, physical, frame, capture_ms, accepted):
        accepted.set()
        from services.inspection_runtime import CameraInspectionOutcome

        started = time.perf_counter()
        try:
            try:
                result = self.runtime._inspect_frame(role, frame, physical_role=physical)
            except RuntimeError as exc:
                # Only a visual miss is a recoverable point NG on a positioned job.
                if self.motion is None or not is_template_match_miss(exc):
                    raise
                result = CameraInspectionOutcome(
                    role=role, result="NG", message=f"{role} 模板匹配失败（{exc}）",
                )
                self.runtime.logAppended.emit(f"[双轴] {result.message}，当前点判 NG")
            outcome = replace(result, capture_ms=float(capture_ms))
        except Exception as exc:
            if self.motion is not None:
                # Wake ManualMotion.move's cancellable wait. Never issue drive commands here.
                self.motion.motion.cancel.set()
                raise
            if self.sequence:
                raise
            outcome = CameraInspectionOutcome(
                role=role, result="NG", message=f"{role} {exc}", capture_ms=float(capture_ms),
            )
        return outcome, (time.perf_counter() - started) * 1000

    def submit(self, role, physical, frame, capture_ms):
        # HikFrame.data is an owned bytes copy, independent of the next SDK buffer.
        self.collect()
        accepted = Event()
        future = self.pool.submit(self._inspect, role, physical, frame, capture_ms, accepted)
        self.pending = (role, physical, future)
        # Hand off the frame before permitting the next axis command. Don't
        # wait for inference, but propagate any already known startup failure.
        if self.motion is not None:
            while not accepted.wait(0.05) and not future.done():
                self.motion.check()
            if future.done():
                self.collect()

    def collect(self, *, cleanup=False):
        if self.pending is None:
            return
        role, physical, future = self.pending
        started = time.perf_counter()
        if not cleanup and (self.motion is not None or self.sequence):
            while not wait([future], timeout=0.05).done:
                if self.sequence:
                    self.sequence.check()
                else:
                    self.motion.check()
        self.pending = None
        outcome, inspect_ms = future.result()
        waited_ms = (time.perf_counter() - started) * 1000
        self.outcomes[role] = outcome
        try:
            self.runtime.logAppended.emit(
                f"[runtime] single-multi-light {role} captured by {physical}, result={outcome.result} "
                f"inspect_ms={inspect_ms:.1f} wait_result_ms={waited_ms:.1f}"
            )
        except Exception:
            pass


def _run_single_multi_light_trigger(runtime, requested_roles=None, *, motion_cycle=None, channels_override=None,
                                    workflow=None, sequence=None):
    from . import controller as runtime_controller_module

    panel_owned = motion_cycle is not None and motion_cycle is getattr(runtime, "_panel_cycle", None)
    channels = channels_for_roles(runtime, requested_roles) if channels_override is None else channels_override
    if workflow:
        channels = workflow.order_channels(channels, requested_roles)
        decision = runtime._scheduler.begin_precheck(
            capture_order=[camera_index_for_role(c["role"]) for c in channels])
    else:
        decision = runtime._scheduler.begin_precheck()
    if not decision.allowed:
        return None

    ok, reason = _precheck_for_capture_channels(runtime, channels)
    if not ok:
        runtime._scheduler.on_precheck_failed()
        return runtime_controller_module.FinalInspectionOutcome(
            final_result="PRECHECK_FAILED",
            camera_outcomes={},
            duration_ms=0,
            error_message=reason,
        )

    started_at = time.perf_counter()
    inspections = _ChannelInspections(runtime, motion_cycle, sequence)
    camera_outcomes = inspections.outcomes
    verified_for_park = False
    try:
        if motion_cycle is not None and not panel_owned:
            motion_cycle.start()
        if motion_cycle is not None:
            runtime._tower_light_controller.enter_inspecting(positioned=True)
        else:
            runtime._tower_light_controller.enter_inspecting()
        if sequence and motion_cycle is not None:
            sequence.motion = motion_cycle
            sequence.run(sequence.program.gaps[0])
        try:
            runtime.logAppended.emit(
                "[runtime] single-multi-light channels: "
                + ", ".join(
                    f"{channel.get('role')}<=physical:{channel.get('physical_role')} "
                    f"light:{channel.get('light_output')}"
                    for channel in channels
                )
            )
        except Exception:
            pass
        shared = shared_camera_channels(channels)
        for position, channel in enumerate(channels):
            virtual_role = str(channel.get("role", "")).strip()
            physical_role = str(channel.get("physical_role", "")).strip()
            # All positions share the single camera light on this cabinet.
            light_index = 1 if panel_owned else light_output_index(channel)
            virtual_index = camera_index_for_role(virtual_role, default=light_index)

            if motion_cycle is not None:
                move_start = time.perf_counter()
                motion_cycle.move_to(virtual_role)
                move_ms = (time.perf_counter() - move_start) * 1000
                # At most one move may overlap inspection. Resolve the previous
                # frame before any positioned I/O or trigger at the new point.
                inspections.collect()
                if sequence:
                    motion_cycle.check_stationary()
                    sequence.run(sequence.program.positioned)
            elif sequence:
                if sequence.program.gaps[position]:
                    inspections.collect()
                sequence.run(sequence.program.gaps[position])

            capture_t0 = time.perf_counter()
            light_prepared = False
            try:
                runtime.logAppended.emit(
                    f"[runtime] single-multi-light capture {virtual_role} "
                    f"<= {physical_role}, light={channel.get('light_output')}, "
                    f"exposure={channel.get('exposure_time_us')}, gain={channel.get('gain')}"
                )
            except Exception:
                pass
            try:
                setup = "preserved"
                if not channel.get("preserve_camera_settings", False):
                    setup = _apply_capture_channel_camera_settings(
                        runtime, dict(channel, shared_camera=physical_role in shared),
                    )
                    if hasattr(runtime._light_controller, "set_camera_light_mode"):
                        runtime._light_controller.set_camera_light_mode(light_index, "board_io")
                configured_at = time.perf_counter()
                try:
                    runtime._light_controller.prepare_capture(light_index)
                    light_prepared = True
                    light_on_at = time.perf_counter()
                    requires_stable_delay = True
                    requires_stable_delay_getter = getattr(
                        runtime._light_controller,
                        "requires_stable_delay",
                        None,
                    )
                    if callable(requires_stable_delay_getter):
                        requires_stable_delay = bool(requires_stable_delay_getter(light_index))
                    stable_delay_ms = _channel_int(channel, "stable_delay_ms", 50)
                    if sequence:
                        sequence.stable_delay(virtual_role, stable_delay_ms, requires_stable_delay)
                    elif stable_delay_ms > 0 and requires_stable_delay:
                        time.sleep(stable_delay_ms / 1000.0)
                    stable_at = time.perf_counter()
                    if motion_cycle is not None:
                        motion_cycle.check_stationary()
                        motion_cycle.report("capturing")
                    runtime._scheduler.on_capture_started(virtual_index)
                    grab_at = time.perf_counter()
                    frame = runtime._frame_grab_service.capture_once(physical_role, timeout_ms=1000)
                    received_at = time.perf_counter()
                finally:
                    if light_prepared or sequence:
                        runtime._light_controller.finish_capture(light_index)
                finished_at = time.perf_counter()
                capture_ms = (finished_at - capture_t0) * 1000.0
                if motion_cycle is not None:
                    motion_cycle.check_stationary()
                    motion_cycle.report("inspecting")
                if physical_role in shared or motion_cycle is not None:
                    try:
                        move_detail = f"move_ms={move_ms:.1f} " if motion_cycle is not None else ""
                        runtime.logAppended.emit(
                            f"[capture-stage] logical={virtual_role} physical={physical_role} "
                            f"{move_detail}"
                            f"frame={getattr(frame, 'frame_num', '-')} setup={setup} "
                            f"setup_ms={(configured_at - capture_t0) * 1000:.1f} "
                            f"light_on_ms={(light_on_at - configured_at) * 1000:.1f} "
                            f"wait_ms={(stable_at - light_on_at) * 1000:.1f} "
                            f"check_ms={(grab_at - stable_at) * 1000:.1f} "
                            f"grab_ms={(received_at - grab_at) * 1000:.1f} "
                            f"light_off_ms={(finished_at - received_at) * 1000:.1f} "
                            f"total_ms={capture_ms:.1f}"
                        )
                    except Exception:
                        pass
                inspections.submit(virtual_role, physical_role, frame, capture_ms)
                if motion_cycle is not None:
                    # Explicit post-capture actions retain their original ordering.
                    if position == len(channels) - 1 or (sequence and sequence.program.captured):
                        inspections.collect()
                    motion_cycle.check_stationary()
                    if position == len(channels) - 1 and motion_cycle.park_target is not None:
                        verified_for_park = (
                            set(camera_outcomes) == set(motion_cycle.points)
                            and all(o.result in ("OK", "NG") for o in camera_outcomes.values())
                        )
            except Exception as channel_exc:
                if motion_cycle is not None or sequence:
                    raise
                capture_ms = (time.perf_counter() - capture_t0) * 1000.0
                inspections.collect()
                camera_outcomes[virtual_role] = runtime_controller_module.CameraInspectionOutcome(
                    role=virtual_role,
                    result="NG",
                    message=f"{virtual_role} {channel_exc}",
                    capture_ms=float(capture_ms),
                    match_ms=0.0,
                    infer_ms=0.0,
                )
                try:
                    runtime.logAppended.emit(
                        f"[runtime] single-multi-light {virtual_role} failed: {channel_exc}"
                    )
                except Exception:
                    pass

            if sequence and motion_cycle is not None:
                sequence.run(sequence.program.captured)
        inspections.collect()
        if motion_cycle is not None:
            if sequence:
                sequence.run(sequence.program.gaps[1])
            if motion_cycle.park_target is not None:
                if not verified_for_park:
                    raise RuntimeError("检测未完整结束，取消返回上下料避让点")
                motion_cycle.return_to_park()
            if sequence:
                sequence.run(sequence.program.gaps[-1])
            if verified_for_park:
                # A YAML action can delay completion after the initial arrival
                # sample. Recheck both positions before accepting the result.
                motion_cycle.check_stationary()
            panel = getattr(runtime, "_axis_panel", None)
            single_park = verified_for_park and panel_owned and getattr(panel, "single_cycle", False)
            if not panel_owned or single_park:
                final_samples = motion_cycle.finish()
                if verified_for_park:
                    motion_cycle.verify_park_stop(final_samples)
                if sequence:
                    sequence.motion = None
            motion_cycle.check()
            verified_for_park = False
        elif sequence:
            sequence.run(sequence.program.gaps[-1])
        runtime._scheduler.on_inspecting_started()
        runtime._scheduler.on_aggregating_started()
        final_ok = (bool(camera_outcomes)
                    and set(camera_outcomes) == {c["role"] for c in channels}
                    and all(outcome.result == "OK" for outcome in camera_outcomes.values()))
        duration_ms = int((time.perf_counter() - started_at) * 1000.0)
        runtime._scheduler.on_completed(final_ok=final_ok)
        if workflow and not sequence:
            workflow.show_result(runtime._tower_light_controller, final_ok)
        elif not workflow and final_ok:
            runtime._tower_light_controller.show_ok()
        elif not workflow:
            runtime._tower_light_controller.show_ng()
        return runtime_controller_module.FinalInspectionOutcome(
            final_result="OK" if final_ok else "NG",
            camera_outcomes=camera_outcomes,
            duration_ms=duration_ms,
        )
    except Exception as exc:
        # A later curtain edge during cleanup must not reclassify a camera fault.
        safety_loss = motion_cycle.safety_input_loss if verified_for_park else ""
        if motion_cycle is not None:
            try:
                motion_cycle.finish()
            except Exception as cleanup_exc:
                exc = RuntimeError(f"{exc}；停止/抱闸失败：{cleanup_exc}")
        # Stop/brake before joining a busy algorithm. Drain before publishing or
        # reusing the runtime's frame and result dictionaries for another part.
        try:
            inspections.collect(cleanup=True)
        except Exception as inspect_exc:
            exc = RuntimeError(f"{exc}；后台检测失败：{inspect_exc}")
        if safety_loss:
            exc = RuntimeError(f"回位中断 · {safety_loss}，{exc}，请核对双轴状态")
            # The product interlock and the machine fault have different resets.
            if not motion_cycle.motion.fault:
                motion_cycle.motion.fault = str(exc)
        duration_ms = int((time.perf_counter() - started_at) * 1000.0)
        try:
            runtime.logAppended.emit(f"[runtime] single-multi-light error: {exc}")
        except Exception:
            pass
        interrupted = bool(safety_loss) and all(o.result == "OK" for o in camera_outcomes.values())
        runtime._scheduler.on_error(lock_as_ng=not interrupted)
        if interrupted:
            runtime._tower_light_controller.all_off()
        else:
            runtime._tower_light_controller.show_ng()
        return runtime_controller_module.FinalInspectionOutcome(
            final_result="INTERRUPTED" if interrupted else "NG",
            camera_outcomes=camera_outcomes,
            duration_ms=duration_ms,
            error_message=str(exc),
        )
    finally:
        inspections.pool.shutdown(wait=True)


def _precheck_for_roles(runtime, roles) -> tuple[bool, str]:
    from . import controller as runtime_controller_module

    if runtime._frame_grab_service is None or not runtime._frame_grab_service.roles():
        return False, "camera not connected"

    requested_role_list = configured_camera_roles(roles or [])
    if not requested_role_list:
        return False, "please enable at least one inspection tool"

    connected_roles = set(runtime._connected_roles())
    missing_roles = [role for role in requested_role_list if role not in connected_roles]
    if missing_roles:
        return False, "required cameras are not connected: " + ", ".join(missing_roles)

    active_roles = set(requested_role_list)

    enabled_items = _enabled_items_for_roles(runtime, active_roles)
    enabled_item_roles = {
        str(item.camera_id or "").strip()
        for item in enabled_items
        if str(item.camera_id or "").strip()
    }
    roles_without_items = [role for role in requested_role_list if role not in enabled_item_roles]
    if roles_without_items:
        return False, "please enable at least one inspection tool for " + ", ".join(roles_without_items)

    unsupported_roles = _unsupported_localization_roles(runtime, requested_role_list)
    if unsupported_roles:
        return (
            False,
            "runtime currently only supports shape/NCC localization for "
            + ", ".join(unsupported_roles),
        )

    models_ready, model_message = _validate_runtime_model_bindings(runtime, enabled_items)
    if not models_ready:
        return False, model_message
    try:
        _warm_runtime_models(runtime, enabled_items)
    except Exception as exc:
        return False, f"model preparation failed: {exc}"

    if runtime_controller_module.frame_to_bgr_image is None:
        return False, "camera frame conversion service is unavailable"
    return True, ""


def _save_frame(runtime, role: str, image) -> str:
    product_dir = str(getattr(runtime._session, "product_dir", "") or "").strip()
    preview_frame = build_runtime_preview_frame(
        role=role,
        image_bgr=image,
        source_path="",
        product_dir=product_dir,
        camera_role=role,
    )
    capture_dt = datetime.now()
    capture_dir = _capture_directory(runtime, capture_dt)
    _ensure_capture_free_space(runtime, capture_dir)
    exported_frame = export_runtime_preview_frame(preview_frame, capture_dir)
    with runtime._frame_lock:
        runtime._last_capture_paths[role] = exported_frame.source_path
        runtime._last_preview_frames[role] = exported_frame
    return exported_frame.source_path


def _inspect_frame(runtime, role: str, frame, *, physical_role: str = ""):
    from . import controller as runtime_controller_module

    product_dir = str(getattr(runtime._session, "product_dir", "") or "")
    trigger_id = str(
        getattr(getattr(runtime, "_last_runtime_result", None), "task_id", "") or ""
    )
    physical_role_text = str(physical_role or role or "").strip()
    camera_serial = str(getattr(frame, "camera_serial", "") or "").strip()
    frame_number = int(getattr(frame, "frame_num", 0) or 0)
    capture_timestamp = int(getattr(frame, "host_timestamp", 0) or 0)
    image = runtime_controller_module.frame_to_bgr_image(frame)
    if image.ndim == 3 and image.shape[2] > 3:
        image = image[:, :, :3]
    correction = lens_correction.prepare_array(
        image, product_dir, role, camera_serial=camera_serial,
    )
    image = correction.image
    runtime.logAppended.emit(
        "[capture] "
        f"trigger={trigger_id or '-'} logical={role} physical={physical_role_text} "
        f"serial={camera_serial or '-'} frame={frame_number} timestamp={capture_timestamp} "
        f"shape={tuple(image.shape)} dtype={image.dtype}"
    )
    preview_frame = build_runtime_preview_frame(
        role=role,
        image_bgr=image,
        trigger_id=trigger_id,
        physical_role=physical_role_text,
        camera_serial=camera_serial,
        frame_number=frame_number,
        capture_timestamp=capture_timestamp,
        source_path="",
        product_dir=product_dir,
        camera_role=role,
        correction_profile_id=correction.profile_id if correction.corrected else "",
    )
    with runtime._frame_lock:
        runtime._last_preview_frames[role] = preview_frame
    # Publish the acquired image immediately.  The finalized preview (with ROI
    # shapes and measurements) is published again after inspection completes.
    runtime.previewUpdated.emit(role, preview_frame)
    lock_wait_t0 = time.perf_counter()
    with runtime._inspect_lock:
        lock_wait_ms = float((time.perf_counter() - lock_wait_t0) * 1000.0)
        execute_t0 = time.perf_counter()
        response = runtime._inspection_executor.execute(
            runtime_controller_module.InspectionExecutionRequest(
                camera_id=role,
                image_path="",
                image_bgr=image,
                items=[item for item in runtime._runtime_context.inspection_items if item.camera_id == role],
                image_prepared=True,
                correction_ms=correction.correction_ms,
            )
        )
        execute_ms = float((time.perf_counter() - execute_t0) * 1000.0)
        runtime._last_item_results_by_camera[role] = list(response.item_results)
    roi_shapes = tuple(getattr(response, "roi_shapes", ()) or ())
    measurements = tuple(getattr(response, "measurements", ()) or ())
    preview_frame = build_runtime_preview_frame(
        role=role,
        image_bgr=image,
        trigger_id=trigger_id,
        physical_role=physical_role_text,
        camera_serial=camera_serial,
        frame_number=frame_number,
        capture_timestamp=capture_timestamp,
        source_path="",
        product_dir=product_dir,
        camera_role=role,
        roi_shapes=roi_shapes,
        measurements=measurements,
        correction_profile_id=correction.profile_id if correction.corrected else "",
    )
    with runtime._frame_lock:
        runtime._last_preview_frames[role] = preview_frame
    message = f"{role} pred={response.result}"
    if response.detail:
        message += f" {response.detail}"
    runtime.logAppended.emit(
        "[inspect] "
        f"trigger={trigger_id or '-'} logical={role} physical={physical_role_text} "
        f"serial={camera_serial or '-'} result={response.result} "
        f"match={float(response.match_ms or 0.0):.1f}ms "
        f"infer={float(response.infer_ms or 0.0):.1f}ms"
    )
    raw_row = dict(getattr(response, "raw_row", {}) or {})
    stage_timing = dict(raw_row.get("timing_breakdown", {}) or {})
    backbone_backend = str(stage_timing.get("backbone_backend", "") or "-").strip() or "-"
    backbone_provider = str(stage_timing.get("backbone_provider", "") or "-").strip() or "-"
    backbone_batch_size = int(stage_timing.get("backbone_batch_size", 0) or 0)
    backbone_chunk_size = int(stage_timing.get("backbone_chunk_size", 0) or 0)
    backbone_chunk_count = int(stage_timing.get("backbone_chunk_count", 0) or 0)
    runtime.logAppended.emit(
        "[inspect-stage] "
        f"trigger={trigger_id or '-'} logical={role} "
        f"lock_wait={lock_wait_ms:.1f}ms execute={execute_ms:.1f}ms "
        f"correction={float(correction.correction_ms):.1f}ms "
        f"model_load={float(stage_timing.get('model_load_ms', 0.0) or 0.0):.1f}ms "
        f"roi_preprocess={float(stage_timing.get('roi_preprocess_ms', 0.0) or 0.0):.1f}ms "
        f"backbone={float(stage_timing.get('backbone_ms', 0.0) or 0.0):.1f}ms "
        f"classify={float(stage_timing.get('classify_ms', 0.0) or 0.0):.1f}ms "
        f"backend={backbone_backend} provider={backbone_provider} "
        f"batch={backbone_batch_size} chunk={backbone_chunk_size} "
        f"calls={backbone_chunk_count}"
    )
    return runtime_controller_module.CameraInspectionOutcome(
        role=role,
        result=response.result,
        message=message,
        match_ms=float(response.match_ms or 0.0),
        infer_ms=float(response.infer_ms or 0.0),
        correction_ms=float(correction.correction_ms),
    )


def _write_release_log(runtime, *, event_type: str, result: str, message: str = "") -> None:
    release_log_service = runtime._release_log_service
    if release_log_service is None:
        return
    runtime._submit_persistence_task(
        _write_release_log_sync,
        runtime,
        release_log_service,
        product_name=runtime._session.current_product,
        recipe_name=_recipe_name_for_roles(runtime, runtime._connected_roles()),
        event_type=event_type,
        result=result,
        message=message,
        runtime_state=runtime._current_runtime_state_text(),
        description=f"release log {event_type}",
    )


def _write_runtime_record(runtime, runtime_result) -> None:
    record_service = runtime._record_service
    runtime_results_store = getattr(runtime, "_runtime_results_store", None)
    if record_service is None and runtime_results_store is None:
        return
    runtime._submit_persistence_task(
        _write_runtime_record_sync,
        runtime,
        record_service,
        runtime_result,
        lock_on_ng=runtime._lock_on_ng,
        description=f"runtime record {getattr(runtime_result, 'task_id', '')}",
    )


def _reload_runtime_context(runtime) -> None:
    try:
        runtime._runtime_context.reload()
    except Exception as exc:
        runtime.logAppended.emit(f"[runtime] failed to reload runtime context: {exc}")



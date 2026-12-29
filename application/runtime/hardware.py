"""Hardware-oriented RuntimeController helpers."""

from __future__ import annotations

import configparser
import json
import os
from pathlib import Path
from typing import Optional

from common.app_paths import packaged_embedding_test_root, packaged_repo_root
from services.machine_io import mapping_path as io_path, validate_wiring
from common.camera_roles import ROLE_TO_CAMERA_INDEX, camera_index_for_role
from .capture_policy import DEFAULT_LIGHT_STABLE_MS
from .capture_channels import physical_connected_roles


def _load_nkio_runtime_options(mapping_path: Path) -> dict[str, str]:
    try:
        payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    result: dict[str, str] = {}
    for key in ("nkio_config_path", "nkio_dll_path"):
        value = payload.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            result[key] = text
    return result


def _emit_io_status(runtime, ready: bool, detail: str, controller=None) -> None:
    runtime._io_ready = bool(ready)
    runtime._io_status_detail = str(detail or "")
    runtime.ioStatusChanged.emit(runtime._io_ready, runtime._io_status_detail, controller)


def _rebuild_runner(runtime, *, frame_grab_service=None) -> bool:
    from . import controller as runtime_controller_module

    if runtime._import_error is not None:
        runtime._update_status(f"运行服务不可用: {runtime._import_error}")
        return False

    # A camera opened during teaching joins the existing I/O session. Never
    # replace its safety inputs or probe for another board under live axes.
    if frame_grab_service is None:
        runtime._stop_di_poller()
        if runtime._io_controller is None or not getattr(runtime._io_controller, "is_open", False):
            if getattr(runtime, "_axis_panel", None) is not None:
                runtime._close_io_controller()
            runtime._io_controller = runtime._try_create_io_controller()
        else:
            runtime._emit_io_status(
                True,
                runtime._io_status_detail or "real IO ready",
                runtime._io_controller,
            )
    runtime._last_record_path = None
    runtime._last_capture_paths = {}
    previous_tower = getattr(runtime, "_tower_light_controller", None)
    if hasattr(previous_tower, "close"):
        previous_tower.close()
    runtime._light_controller = runtime_controller_module._UiOnlyLightController()
    runtime._tower_light_controller = runtime_controller_module._UiOnlyTowerLightController()
    if getattr(runtime._io_controller, "is_open", False):
        runtime._light_controller = runtime_controller_module.LightController(
            runtime._io_controller,
            supported_cameras=ROLE_TO_CAMERA_INDEX.values(),
        )
        tower_settings = dict(getattr(runtime, "_tower_light_settings", {}) or {})
        runtime._tower_light_controller = runtime_controller_module.TowerLightController(
            runtime._io_controller,
            ok_flash_ms=int(tower_settings.get("ok_flash_ms", 200) or 200),
            ng_flash_ms=int(tower_settings.get("ng_flash_ms", 200) or 200),
            ng_buzzer_ms=int(tower_settings.get("ng_buzzer_ms", 500) or 0),
            blink_while_inspecting=getattr(runtime, "io_profile", "legacy") == "legacy",
            idle_blue_delay_s=0 if getattr(runtime, "io_profile", "") == "axis" else int(tower_settings.get("idle_blue_delay_ms", 30000)) / 1000.0,
        )
    if frame_grab_service is None:
        frame_grab_service = runtime_controller_module.FrameGrabService(runtime_controller_module.HikCameraManager())
    if getattr(runtime, "io_profile", "legacy") == "axis" and runtime._io_controller is not None:
        # Older cabinets had no NG-box input and did not lock after NG.
        has_ng_box = "ng_box" in runtime._io_controller.mapping.di_names()
        runtime._lock_on_ng = runtime._ng_lock_requested and has_ng_box
        if runtime._ng_lock_requested and not has_ng_box:
            runtime.logAppended.emit("[双轴] 当前接线未配置 NG 盒输入，沿用旧版双轴流程，NG 后不锁定")
    runtime._scheduler = runtime_controller_module.InspectionScheduler(
        state_machine=runtime_controller_module.RunStateMachine(),
        permission_manager=runtime._permission_manager,
        lock_on_ng=runtime._lock_on_ng,
    )
    records_dir = str(getattr(runtime, "_runtime_records_dir", Path(runtime._session.product_dir) / "runtime_records"))
    release_logs_dir = os.path.join(runtime._session.product_dir, "release_logs")
    os.makedirs(records_dir, exist_ok=True)
    os.makedirs(release_logs_dir, exist_ok=True)
    runtime._record_service = runtime_controller_module.TestRecordService(
        runtime_controller_module.CsvRecordWriter(records_dir)
    )
    runtime._release_log_service = runtime_controller_module.ReleaseLogService(
        runtime_controller_module.CsvReleaseLogWriter(release_logs_dir)
    )
    runtime._runner = runtime_controller_module.InspectionRuntime(
        scheduler=runtime._scheduler,
        permission_manager=runtime._permission_manager,
        frame_grab_service=frame_grab_service,
        light_controller=runtime._light_controller,
        tower_light_controller=runtime._tower_light_controller,
        inspect_callback=runtime._inspect_frame,
        precheck_callback=runtime._precheck,
        role_to_camera_index=dict(ROLE_TO_CAMERA_INDEX),
        light_stable_ms=DEFAULT_LIGHT_STABLE_MS,
    )
    runtime._tower_light_controller.enter_waiting()
    runtime._camera_manager = frame_grab_service.manager
    runtime._frame_grab_service = frame_grab_service
    return True


def _try_create_io_controller(runtime, *, source="相机连接"):
    from . import controller as runtime_controller_module
    from .io_startup import IoStartup

    profile = getattr(runtime, "io_profile", "legacy")
    attempt = IoStartup(profile, source)
    controller = None
    try:
        if getattr(runtime, "_import_error", None) is not None:
            raise RuntimeError(f"runtime import error: {runtime._import_error}")
        if any(item is None for item in (runtime_controller_module.DiMonitor,
                                         runtime_controller_module.IoManager,
                                         runtime_controller_module.LightController,
                                         runtime_controller_module.TowerLightController)):
            raise RuntimeError("real IO controller unavailable")

        attempt.stage = "点位映射"
        attempt.mapping = io_path(packaged_embedding_test_root(__file__), profile)
        if not attempt.mapping.is_file():
            raise FileNotFoundError(f"missing IO mapping config: {attempt.mapping}")
        if profile == "axis":
            validate_wiring(attempt.mapping)
        else:
            from devices.io_mapping import IoMapping
            IoMapping.from_json_file(attempt.mapping)

        attempt.stage = "板卡配置"
        options = _load_nkio_runtime_options(attempt.mapping)
        configured = options.get("nkio_config_path")
        attempt.ini = Path(configured) if configured else runtime._find_nkio_config_path()
        if not attempt.ini or not Path(attempt.ini).is_file():
            raise FileNotFoundError(f"missing nkio_config.ini: {attempt.ini or 'select.ini'}")

        attempt.stage = "加载 DLL"
        attempt.dll = options.get("nkio_dll_path")
        attempt.record("begin")
        controller = runtime_controller_module.IoManager.from_config_file(
            attempt.ini, attempt.mapping, dll_path=attempt.dll)
        raw = getattr(getattr(controller, "board", None), "raw", None)
        attempt.dll = getattr(raw, "dll_path", attempt.dll)
        attempt.stage = "板卡初始化"
        attempt.record("opening")
        controller.open()
        if profile == "axis":
            from .axis_panel import AxisPanel
            attempt.stage = "双轴输出初始化"
            controller.clear_outputs()
            attempt.stage = "双轴面板"
            panel = AxisPanel(runtime, controller)
            panel.start()
            runtime._axis_panel = panel
    except Exception as exc:
        if controller is not None and getattr(controller, "is_open", False):
            try:
                controller.close()
            except Exception as cleanup_error:
                exc.add_note(f"板卡关闭失败 {cleanup_error}")
        detail = attempt.failure(exc)
        runtime.logAppended.emit(f"[IO] {detail.splitlines()[0]}  {exc}")
        runtime._emit_io_status(False, detail)
        return None

    attempt.stage = "就绪"
    attempt.record("ready")
    runtime.logAppended.emit(f"[IO] using real IO: {attempt.ini}")
    runtime._emit_io_status(True, f"real IO ready: {attempt.ini}", controller)
    return controller


def _initialize_startup_io(runtime, force: bool = False) -> bool:
    if force and getattr(runtime, "_axis_panel", None) is not None and (runtime._busy or runtime._di_poller is not None):
        runtime.logAppended.emit("[IO] 请先停止运行并断开相机再重新初始化")
        return False
    if runtime._io_controller is not None and getattr(runtime._io_controller, "is_open", False) and not force:
        runtime._emit_io_status(True, runtime._io_status_detail or "real IO ready", runtime._io_controller)
        return True
    if runtime._io_controller is not None:
        runtime._close_io_controller()
    runtime._io_controller = runtime._try_create_io_controller(source="手动重试" if force else "启动或监听")
    return runtime._io_controller is not None


def _close_io_controller(runtime) -> None:
    from .product_io import disarm
    disarm(runtime)
    test = getattr(runtime, "_io_test", None)
    if test is not None:
        test.stop_and_wait()
    if getattr(runtime, "_axis_panel", None) is not None:
        runtime._axis_panel.close()
        runtime._axis_panel = None
    _stop_inspection_lights(runtime)
    if runtime._io_controller is not None:
        try:
            runtime._io_controller.close()
        except Exception as exc:
            runtime.logAppended.emit(f"[IO] 关闭板卡失败 · {exc}")
            runtime._emit_io_status(False, f"I/O 关闭失败 · {exc}")
            return
        runtime._emit_io_status(False, "IO closed")


def _stop_inspection_lights(runtime) -> None:
    # Do not clear the entire board. The axis panel owns the cabinet lamps.
    if hasattr(runtime._tower_light_controller, "close"):
        try:
            runtime._tower_light_controller.close()
        except Exception:
            pass
    if hasattr(runtime._light_controller, "turn_off_all"):
        try:
            runtime._light_controller.turn_off_all()
        except Exception:
            pass
    if runtime._io_controller is not None:
        try:
            if hasattr(runtime._tower_light_controller, "all_off"):
                runtime._tower_light_controller.all_off()
        except Exception:
            pass


def _start_di_poller_if_available(runtime) -> None:
    from . import controller as runtime_controller_module

    runtime._stop_di_poller()
    from .product_io import selected
    try:
        if selected(runtime):
            return
    except (OSError, ValueError) as exc:
        runtime.logAppended.emit(f"[流程] 无法启动监听，{exc}")
        return
    if getattr(runtime, "io_profile", "legacy") != "legacy":
        panel = runtime._axis_panel
        if panel is not None:
            runtime._di_poller = panel
            with panel.lock:
                panel.armed = True
            if "ng_box" not in panel.io.mapping.di_names():
                runtime.ngBoxSignalChanged.emit(False)
            if panel.single_cycle:
                panel.log("单件模式：完成现场安全复位后，在运行界面按绿钮或踩脚踏启动一件")
            else:
                panel.log("相机已连接，请确认光栅无遮挡后按面板启动")
        return
    if runtime._io_controller is None or runtime_controller_module.DiMonitor is None:
        return
    try:
        configured = runtime._io_controller.mapping.di_names()
        from services.workflow_io import RESERVED_INPUTS
        from .workflow import trigger_origin
        inputs = [name for name in configured if name == "ng_box" or name not in RESERVED_INPUTS]
        if "foot_switch" not in configured:
            runtime.logAppended.emit("[IO] foot_switch is not mapped; pedal triggering is unavailable")
        if "ng_box" not in configured:
            runtime.logAppended.emit("[IO] ng_box is not mapped; NG-box confirmation is unavailable")
        if not inputs:
            return
        poller = runtime_controller_module.DiMonitor(
            runtime._io_controller,
            input_names=inputs,
            poll_interval_ms=20,
            debounce_ms=50,
        )
        def route_input(event):
            if event.name == "ng_box":
                runtime._ngBoxEvent.emit(event)
                return
            if getattr(runtime, "_manual_motion_active", False) or getattr(runtime, "_busy", False):
                return
            try:
                origin = trigger_origin(runtime, event)
                if origin:
                    runtime._workflowEdge.emit(poller, origin)
            except Exception as exc:
                runtime.logAppended.emit(f"[流程] 输入 {event.name} 触发已忽略，{exc}")

        poller.add_change_callback(route_input)
        poller.start()
        runtime.ngBoxSignalChanged.emit(bool(poller.snapshot().get("ng_box", False)))
    except Exception as exc:
        runtime.logAppended.emit(f"[IO] failed to start foot-switch / NG-box DI monitor: {exc}")
        return
    runtime._di_poller = poller
    runtime.logAppended.emit(f"[IO] DI monitor started: {', '.join(inputs)}")


def _stop_di_poller(runtime) -> None:
    if runtime._di_poller is None:
        return
    try:
        runtime._di_poller.stop()
    except Exception:
        pass
    runtime._di_poller = None
    runtime.ngBoxSignalChanged.emit(False)


def _on_foot_switch_rising(runtime, event) -> None:
    # Drop at the source so a queued Qt event cannot start a cycle after the dialog closes.
    if getattr(runtime, "_manual_motion_active", False):
        return
    runtime.logAppended.emit(f"[foot-switch] rising edge detected: {event.name}")
    runtime._footSwitchPressed.emit()


def _find_nkio_config_path(runtime) -> Optional[Path]:
    repo_root = packaged_repo_root(__file__)
    select_ini = repo_root / "NKDIOLC_SDK" / "Bin" / "select.ini"
    if select_ini.exists():
        parser = configparser.ConfigParser()
        parser.optionxform = str
        try:
            parser.read(select_ini, encoding="utf-8")
        except Exception:
            parser = None
        if parser is not None and parser.has_section("SELECTED"):
            config_path = str(parser.get("SELECTED", "ConfigPath", fallback="") or "").strip()
            if config_path:
                relative_path = config_path.lstrip("/\\").replace("/", "\\")
                candidate = repo_root / "NKDIOLC_SDK" / "Bin" / Path(relative_path)
                if candidate.exists():
                    return candidate

    candidates = [
        repo_root / "NKDIOLC_SDK" / "Sample" / "C#" / "NK_IO_LC_TEST_CSharp" / "bin" / "x64" / "Debug" / "NP-6133-16I16O" / "nkio_config.ini",
        repo_root / "NKDIOLC_SDK" / "Bin" / "NP-6133-16I16O" / "nkio_config.ini",
        repo_root / "NKDIOLC_SDK" / "ConfigFile" / "NP-6133-16I16O" / "nkio_config.ini",
        repo_root / "NKDIOLC_SDK" / "ConfigFile" / "J1900" / "NP-6133-16I16O" / "nkio_config.ini",
        repo_root / "NKDIOLC_SDK" / "Bin" / "NP-61x0-16I16O" / "nkio_config.ini",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _matching_runtime_roles_by_serial(runtime, serial: str) -> list[str]:
    serial_text = str(serial).strip()
    if not serial_text or runtime._frame_grab_service is None:
        return []
    matched_roles: list[str] = []
    for role in physical_connected_roles(runtime):
        try:
            device = runtime._frame_grab_service.get_device(role)
        except Exception:
            continue
        if str(getattr(device, "serial_number", "") or "").strip() == serial_text:
            matched_roles.append(role)
    return matched_roles


def _apply_camera_settings_now(
    runtime,
    serial: str,
    settings_payload,
    *,
    matched_roles: Optional[list[str]] = None,
) -> None:
    from . import controller as runtime_controller_module

    if runtime._frame_grab_service is None or runtime_controller_module.HikCameraSettings is None:
        return
    roles = matched_roles if matched_roles is not None else runtime._matching_runtime_roles_by_serial(serial)
    if not roles:
        return
    for role in roles:
        effective_payload = (
            dict(settings_payload)
            if settings_payload
            else (runtime._camera_settings_store.load_for_role(role, serial=serial) or {})
        )
        if hasattr(runtime._light_controller, "set_camera_light_mode"):
            camera_index = camera_index_for_role(role)
            if camera_index > 0:
                runtime._light_controller.set_camera_light_mode(
                    camera_index,
                    runtime_controller_module.light_source_mode_from_mapping(effective_payload),
                )
        settings = runtime_controller_module.HikCameraSettings(
            **runtime_controller_module.hik_settings_kwargs_from_mapping(
                effective_payload,
                default_trigger_mode="continuous",
            )
        )
        device = runtime._frame_grab_service.get_device(role)
        device.apply_settings(settings)


def reset_all_camera_triggers_off(runtime) -> None:
    from . import controller as runtime_controller_module

    if (
        runtime._import_error is not None
        or runtime_controller_module.HikCameraManager is None
        or runtime_controller_module.HikCameraSettings is None
    ):
        return

    manager = runtime_controller_module.HikCameraManager()
    failures: list[str] = []
    try:
        infos = manager.enumerate_cameras()
        for info in infos:
            serial_text = str(info.serial_number or "").strip()
            if not serial_text:
                continue
            saved_settings = runtime._camera_settings_store.load_for_serial(serial_text) or {}
            settings = runtime_controller_module.HikCameraSettings(
                **runtime_controller_module.hik_settings_kwargs_from_mapping(
                    saved_settings,
                    default_trigger_mode="continuous",
                    force_trigger_mode="continuous",
                )
            )
            try:
                device = manager.open_camera(serial_text, settings=settings)
                device.close()
            except Exception as exc:
                failures.append(f"{serial_text}: {exc}")
    except Exception as exc:
        runtime.logAppended.emit(f"[camera] startup trigger reset failed: {exc}")
        runtime._update_status(f"startup trigger reset failed: {exc}")
        return
    finally:
        try:
            manager.close()
        except Exception:
            pass

    if failures:
        runtime.logAppended.emit("[camera] startup trigger reset partial failure")
        runtime._update_status("startup trigger reset partial failure")
        return

    runtime.logAppended.emit("[camera] startup trigger reset complete")
    runtime._update_status("startup camera trigger=off")


def _set_busy(runtime, busy: bool) -> None:
    runtime._busy = bool(busy)
    runtime.busyChanged.emit(runtime._busy)
    if not runtime._busy:
        runtime._flush_pending_camera_settings()


def _flush_pending_camera_settings(runtime) -> None:
    if not runtime._pending_camera_settings_by_serial:
        return
    pending = dict(runtime._pending_camera_settings_by_serial)
    runtime._pending_camera_settings_by_serial.clear()
    for serial_text, payload in pending.items():
        matched_roles = runtime._matching_runtime_roles_by_serial(serial_text)
        if not matched_roles:
            continue
        try:
            runtime._apply_camera_settings_now(serial_text, payload, matched_roles=matched_roles)
        except Exception as exc:
            runtime.errorOccurred.emit(f"Failed to sync runtime camera settings: {exc}")
            runtime.logAppended.emit(f"[camera] runtime settings sync failed for {serial_text}: {exc}")
            runtime._update_status(f"camera settings sync failed: {exc}")
            continue
        runtime.logAppended.emit(f"[camera] runtime settings synced for {serial_text}")
        runtime._update_status(f"camera settings synced: {serial_text}")

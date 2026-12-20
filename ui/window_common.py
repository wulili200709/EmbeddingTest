from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from common import labelme_io
from common.safe_io import load_json_with_backup
from common.localization_methods import normalize_loc_method
from common.app_paths import SESSION_DIRECTORY, packaged_embedding_test_root, writable_embedding_test_root
from common.camera_roles import DEFAULT_CAMERA_ROLE, camera_role_from_text, normalize_camera_role
from common.runtime_camera_logging import (
    detailed_camera_diagnostics_enabled,
    record_runtime_camera_message,
)
from application import AlgorithmController, ProductSession
from application.runtime.preview_frame import RuntimePreviewFrame, RuntimePreviewShape
from application.runtime.preview_frame import read_exported_runtime_preview_measurements
from shape.core import locator as shape_locator
from ui.i18n import tr
from ui.roi_overlay_colors import is_roi_label, overlay_style_for_label, search_region_style


_RUNTIME_OVERLAY_WIDTH_MULTIPLIER = 1.5
_RUNTIME_CENTER_DISTANCE_OK_COLORS = (
    QtGui.QColor("#22c55e"),
    QtGui.QColor("#40c4ff"),
    QtGui.QColor("#f59e0b"),
    QtGui.QColor("#c084fc"),
)


def embedding_test_root(anchor_file: str) -> Path:
    return packaged_embedding_test_root(anchor_file)


def _camera_role_from_path(path: str) -> str:
    return camera_role_from_text(Path(path).name, default=DEFAULT_CAMERA_ROLE)


def default_session_dir(anchor_file: str) -> str:
    return str(writable_embedding_test_root(anchor_file) / SESSION_DIRECTORY)


def build_default_session_and_algo(anchor_file: str) -> tuple[ProductSession, AlgorithmController]:
    session = ProductSession(default_session_dir(anchor_file))
    session.load()
    session.switch_product(session.current_product)
    algo = AlgorithmController()
    return session, algo


def detect_runtime_import_error() -> Optional[Exception]:
    try:
        from services import CameraInspectionOutcome  # noqa: F401

        return None
    except Exception as exc:
        return exc


def connect_runtime_refresh_sources(tool_page, runtime_ctrl, *, session_loaded_message: str) -> None:
    tool_page.sessionLoaded.connect(
        lambda: runtime_ctrl.refresh_all_status(session_loaded_message)
    )
    tool_page.inspectionItemsChanged.connect(
        lambda: runtime_ctrl.refresh_all_status(tr("status.inspection_items_synced"))
    )


def connect_runtime_page(
    runtime_page,
    runtime_ctrl,
    *,
    connect_handler=None,
    disconnect_handler=None,
    trigger_handler=None,
    trigger_camera_handler=None,
    release_handler=None,
) -> None:
    runtime_page.refreshCamerasRequested.connect(runtime_ctrl.refresh_cameras)
    runtime_page.connectCamerasRequested.connect(connect_handler or runtime_ctrl.connect_cameras)
    runtime_page.disconnectCamerasRequested.connect(disconnect_handler or runtime_ctrl.disconnect)
    runtime_page.triggerRequested.connect(trigger_handler or runtime_ctrl.trigger)
    runtime_page.triggerCameraRequested.connect(trigger_camera_handler or runtime_ctrl.trigger_camera)
    runtime_page.releaseRequested.connect(release_handler or runtime_ctrl.release)

    runtime_ctrl.runtimeStateChanged.connect(runtime_page.set_runtime_state)
    runtime_ctrl.productNameChanged.connect(runtime_page.set_current_product)
    runtime_ctrl.permissionStatusChanged.connect(runtime_page.set_permission_status)
    runtime_ctrl.connectionStatusChanged.connect(runtime_page.set_connection_status)
    runtime_ctrl.towerLightStatusChanged.connect(runtime_page.set_tower_light_status)
    runtime_ctrl.statusMessageChanged.connect(runtime_page.set_runtime_status)
    runtime_ctrl.recordPathChanged.connect(runtime_page.set_record_path)
    runtime_ctrl.camerasEnumerated.connect(runtime_page.set_available_cameras)
    runtime_ctrl.logAppended.connect(runtime_page.append_log)
    runtime_ctrl.busyChanged.connect(runtime_page.set_busy)
    runtime_ctrl.triggerResultReady.connect(runtime_page.set_final_result)
    runtime_ctrl.cameraResultsChanged.connect(runtime_page.set_camera_results)
    runtime_ctrl.durationChanged.connect(runtime_page.set_duration_ms)
    runtime_ctrl.timingBreakdownChanged.connect(runtime_page.set_timing_breakdown)
    runtime_ctrl.cameraViewsCleared.connect(runtime_page.clear_camera_views)
    # Queue worker events automatically, but keep same-thread starts in order
    # with triggerResultReady so a finished cycle cannot revert to inspecting.
    runtime_ctrl.previewCycleStarted.connect(runtime_page.begin_camera_preview_cycle)
    runtime_ctrl.activeCameraRolesChanged.connect(runtime_page.set_active_camera_roles)
    runtime_ctrl.physicalCameraRolesChanged.connect(runtime_page.set_physical_camera_roles)
    runtime_ctrl.physicalCameraBindingsChanged.connect(runtime_page.set_physical_camera_bindings)
    runtime_ctrl.inspectionItemsChanged.connect(runtime_page.set_inspection_items)


def connect_runtime_dialogs(window: QtWidgets.QWidget, runtime_ctrl) -> None:
    runtime_ctrl.warningOccurred.connect(
        lambda msg: QtWidgets.QMessageBox.warning(window, tr("workspace.runtime"), msg)
    )
    runtime_ctrl.errorOccurred.connect(
        lambda msg: QtWidgets.QMessageBox.critical(window, tr("runtime.state.Error"), msg)
    )
    runtime_ctrl.infoOccurred.connect(
        lambda msg: QtWidgets.QMessageBox.information(window, tr("workspace.runtime"), msg)
    )


def update_runtime_preview(runtime_page, role: str, source: object) -> None:
    signal_role = normalize_camera_role(role)
    role_text = signal_role
    if isinstance(source, RuntimePreviewFrame):
        # The frame carries the authoritative acquisition role.  This keeps a
        # Cam3 frame from being painted onto Cam1 if a stale signal argument is
        # ever delivered.
        role_text = normalize_camera_role(source.role) or role_text
    if not role_text:
        return
    is_ui_thread = QtCore.QThread.currentThread() == runtime_page.thread()
    if detailed_camera_diagnostics_enabled():
        image = np.asarray(source.image_bgr) if isinstance(source, RuntimePreviewFrame) else None
        slot_roles = list(getattr(runtime_page, "_camera_slot_roles", []) or [])
        slot_index = slot_roles.index(role_text) + 1 if role_text in slot_roles else 0
        record_runtime_camera_message(
            "[preview-route] "
            f"signal_role={signal_role or '-'} frame_role="
            f"{str(getattr(source, 'role', '') or '-')} target={role_text} "
            f"canvas={slot_index or '-'} trigger="
            f"{str(getattr(source, 'trigger_id', '') or '-')} "
            f"shape={tuple(image.shape) if image is not None else '-'} "
            f"dtype={str(image.dtype) if image is not None else '-'} "
            f"ui_thread={is_ui_thread}"
        )
    accepts_preview = getattr(runtime_page, "accepts_camera_preview", None)
    if callable(accepts_preview) and not bool(accepts_preview(role_text, source)):
        return

    try:
        display_size = _runtime_preview_display_size(runtime_page, role_text)
        if hasattr(runtime_page, "set_camera_preview_source"):
            runtime_page.set_camera_preview_source(role_text, source)
        if isinstance(source, RuntimePreviewFrame):
            render_started = time.perf_counter()
            roi_statuses = {}
            if hasattr(runtime_page, "roi_statuses_for_camera"):
                roi_statuses = dict(runtime_page.roi_statuses_for_camera(role_text) or {})
            visible_roi_labels = _runtime_visible_roi_labels(runtime_page, role_text)
            pixmap = _render_runtime_overlay_pixmap(
                source,
                roi_statuses=roi_statuses,
                visible_roi_labels=visible_roi_labels,
                display_size=display_size,
            )
            if pixmap.isNull():
                raise RuntimeError("preview conversion returned a null pixmap")
            runtime_page.set_camera_pixmap(role_text, pixmap)
            render_ms = (time.perf_counter() - render_started) * 1000.0
            if detailed_camera_diagnostics_enabled():
                view = getattr(runtime_page, f"view_{role_text}", None)
                slot_roles = list(getattr(runtime_page, "_camera_slot_roles", []) or [])
                slot_index = slot_roles.index(role_text) if role_text in slot_roles else -1
                slots = list(getattr(runtime_page, "_camera_slots", []) or [])
                slot = slots[slot_index] if 0 <= slot_index < len(slots) else None
                record_runtime_camera_message(
                    "[preview-render] "
                    f"target={role_text} trigger={source.trigger_id or '-'} "
                    f"pixmap={pixmap.width()}x{pixmap.height()} ui_thread={is_ui_thread} "
                    f"view_visible={bool(view is not None and view.isVisible())} "
                    f"view_size="
                    f"{view.width() if view is not None else 0}x"
                    f"{view.height() if view is not None else 0} "
                    f"slot_bound={bool(slot is not None and getattr(slot, '_view', None) is view)} "
                    f"render_ms={render_ms:.1f}"
                )
            return

        path = str(source or "").strip()
        if path and Path(path).exists():
            roi_statuses = {}
            if hasattr(runtime_page, "roi_statuses_for_camera"):
                roi_statuses = dict(runtime_page.roi_statuses_for_camera(role_text) or {})
            visible_roi_labels = _runtime_visible_roi_labels(runtime_page, role_text)
            pixmap = _render_runtime_overlay_pixmap(
                path,
                roi_statuses=roi_statuses,
                visible_roi_labels=visible_roi_labels,
                display_size=display_size,
            )
            if pixmap.isNull():
                raise RuntimeError("preview image path returned a null pixmap")
            runtime_page.set_camera_pixmap(role_text, pixmap)
            return
        runtime_page.set_camera_pixmap(
            role_text,
            None,
            placeholder=tr("runtime.camera_placeholder", role=role_text.upper()),
        )
    except Exception as exc:
        record_runtime_camera_message(
            "[preview-render-error] "
            f"target={role_text} trigger={str(getattr(source, 'trigger_id', '') or '-')} "
            f"ui_thread={is_ui_thread} error={type(exc).__name__}: {exc}"
        )
        runtime_page.set_camera_pixmap(
            role_text,
            None,
            placeholder=tr("runtime.camera_placeholder", role=role_text.upper()),
        )


def _runtime_preview_display_size(runtime_page, role: str) -> QtCore.QSize | None:
    role_text = normalize_camera_role(role, default=DEFAULT_CAMERA_ROLE)
    view_name = f"view_{role_text}"
    view = getattr(runtime_page, view_name, None)
    if view is None or not hasattr(view, "size"):
        return None
    size = view.size()
    if size.width() <= 0 or size.height() <= 0:
        return None
    return QtCore.QSize(size)


def _runtime_visible_roi_labels(runtime_page, role: str) -> set[str] | None:
    getter = getattr(runtime_page, "roi_labels_for_camera", None)
    if not callable(getter):
        return None
    return {str(label).strip() for label in getter(role) or set() if str(label).strip()}


def _render_runtime_overlay_pixmap(
    source: str | RuntimePreviewFrame,
    *,
    roi_statuses: Optional[dict[str, str]] = None,
    visible_roi_labels: Optional[set[str]] = None,
    display_size: QtCore.QSize | None = None,
) -> QtGui.QPixmap:
    pixmap = _runtime_source_pixmap(source)
    if pixmap.isNull():
        return pixmap

    canvas = QtGui.QPixmap(pixmap)
    painter = QtGui.QPainter(canvas)
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    overlay_scale = _runtime_measurement_overlay_scale(canvas.size(), display_size)

    _draw_runtime_search_region(painter, source, overlay_scale=overlay_scale)
    _draw_runtime_roi_shapes(
        painter,
        source,
        roi_statuses=roi_statuses,
        visible_roi_labels=visible_roi_labels,
        overlay_scale=overlay_scale,
    )
    _draw_runtime_measurements(painter, source, canvas.size(), display_size=display_size)

    painter.end()
    return canvas


def _runtime_source_pixmap(source: str | RuntimePreviewFrame) -> QtGui.QPixmap:
    if isinstance(source, RuntimePreviewFrame):
        image = _runtime_preview_uint8(source.image_bgr)
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            gray = np.ascontiguousarray(image.reshape(image.shape[0], image.shape[1]))
            qimage = QtGui.QImage(
                gray.data,
                int(gray.shape[1]),
                int(gray.shape[0]),
                int(gray.strides[0]),
                QtGui.QImage.Format_Grayscale8,
            )
            qimage = qimage.copy()
            if qimage.isNull():
                raise RuntimeError("failed to construct grayscale QImage")
            return QtGui.QPixmap.fromImage(qimage)
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError(f"unsupported preview image shape: {image.shape}")
        # RuntimePreviewFrame stores BGR data.  Qt supports BGR888 directly;
        # avoiding a full-frame BGR->RGB reverse/copy saves tens of
        # milliseconds for typical 2448x1500 industrial-camera frames.
        bgr = np.ascontiguousarray(image[:, :, :3])
        qimage = QtGui.QImage(
            bgr.data,
            int(bgr.shape[1]),
            int(bgr.shape[0]),
            int(bgr.strides[0]),
            QtGui.QImage.Format_BGR888,
        )
        if qimage.isNull():
            raise RuntimeError("failed to construct BGR QImage")
        return QtGui.QPixmap.fromImage(qimage)
    return QtGui.QPixmap(str(source or ""))


def _runtime_preview_uint8(image_source) -> np.ndarray:
    image = np.asarray(image_source)
    if image.size <= 0 or image.ndim not in {2, 3}:
        raise ValueError(f"invalid preview image shape: {image.shape}")
    if image.dtype == np.uint8:
        return image
    numeric = np.nan_to_num(image.astype(np.float32, copy=False))
    minimum = float(numeric.min())
    maximum = float(numeric.max())
    if 0.0 <= minimum and maximum <= 255.0:
        return np.clip(numeric, 0.0, 255.0).astype(np.uint8)
    if maximum <= minimum:
        return np.zeros(image.shape, dtype=np.uint8)
    scaled = (numeric - minimum) * (255.0 / (maximum - minimum))
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _draw_runtime_search_region(
    painter: QtGui.QPainter,
    source: str | RuntimePreviewFrame,
    *,
    overlay_scale: float = 1.0,
) -> None:
    if isinstance(source, RuntimePreviewFrame):
        product_dir = str(source.product_dir or "").strip()
        camera_role = str(source.camera_role or source.role or "cam1").strip() or "cam1"
    else:
        path = str(source or "").strip()
        product_dir = str(Path(path).resolve().parent.parent) if path else ""
        camera_role = _camera_role_from_path(path)
    if not product_dir:
        return
    try:
        session = load_json_with_backup(Path(product_dir) / "session.json", default={})
        methods = session.get("loc_methods", {}) or {}
        method = normalize_loc_method(methods.get(camera_role, session.get("loc_method")))
        if method == "ncc":
            return
        recipe = shape_locator.load_recipe_for_product(product_dir, camera_role, method)
    except Exception:
        return

    points = [
        (float(pt[0]), float(pt[1]))
        for pt in (getattr(recipe, "search_points", None) or [])
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    ]
    if len(points) < 2:
        return

    color, width, dash = search_region_style()
    pen = QtGui.QPen(color)
    # The pixmap is drawn at source resolution and scaled by RuntimeImageView
    # afterwards.  Compensate here so its visible stroke width does not depend
    # on a camera's source resolution.
    pen.setWidthF(max(0.5, float(width) * float(overlay_scale)))
    pen.setStyle(QtCore.Qt.DashLine if dash else QtCore.Qt.SolidLine)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.NoBrush)

    if str(getattr(recipe, "search_shape_type", "rectangle") or "rectangle") == "rectangle" and len(points) == 2:
        (x0, y0), (x1, y1) = points[:2]
        rect = QtCore.QRectF(
            min(x0, x1),
            min(y0, y1),
            abs(x1 - x0),
            abs(y1 - y0),
        )
        painter.drawRect(rect)
        return

    polygon = QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in points])
    painter.drawPolygon(polygon)


def _draw_runtime_roi_shapes(
    painter: QtGui.QPainter,
    source: str | RuntimePreviewFrame,
    *,
    roi_statuses: Optional[dict[str, str]] = None,
    visible_roi_labels: Optional[set[str]] = None,
    overlay_scale: float = 1.0,
) -> None:
    roi_statuses = {
        str(label).strip(): str(status or "").strip().lower()
        for label, status in dict(roi_statuses or {}).items()
        if str(label).strip()
    }
    visible_roi_labels = (
        {str(label).strip() for label in visible_roi_labels if str(label).strip()}
        if visible_roi_labels is not None
        else None
    )
    shapes = _runtime_source_shapes(source)
    if not shapes:
        return

    shape_by_label = {shape.label: shape for shape in shapes if str(shape.label).strip()}

    def draw_shape(label: str, color: QtGui.QColor, *, width: float = 2.0, dash: bool = False) -> bool:
        shape = shape_by_label.get(label)
        if shape is None:
            return False
        runtime_width = max(
            1.0,
            float(width) * _RUNTIME_OVERLAY_WIDTH_MULTIPLIER * float(overlay_scale),
        )
        if shape.shape_type == "polygon" and len(shape.points) >= 3:
            pen = QtGui.QPen(color)
            pen.setWidthF(runtime_width)
            pen.setStyle(QtCore.Qt.DashLine if dash else QtCore.Qt.SolidLine)
            painter.setPen(pen)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in shape.points]))
            return True

        xywh = _runtime_shape_xywh(shape)
        if xywh is not None:
            x, y, w, h = xywh
            pen = QtGui.QPen(color)
            pen.setWidthF(runtime_width)
            pen.setStyle(QtCore.Qt.DashLine if dash else QtCore.Qt.SolidLine)
            painter.setPen(pen)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRect(QtCore.QRectF(float(x), float(y), float(w), float(h)))
            return True
        return False

    seen_labels: set[str] = set()
    for label in _sorted_runtime_shape_labels(shapes):
        if visible_roi_labels is not None and is_roi_label(label) and label not in visible_roi_labels:
            continue
        seen_labels.add(label)
        color, width, dash = overlay_style_for_label(label, status=roi_statuses.get(label, ""))
        draw_shape(label, color, width=width, dash=dash)

    for label in ["anchor", "roi", "anchor_mask"]:
        if label in seen_labels:
            continue
        if visible_roi_labels is not None and is_roi_label(label) and label not in visible_roi_labels:
            continue
        color, width, dash = overlay_style_for_label(label, status=roi_statuses.get(label, ""))
        draw_shape(label, color, width=width, dash=dash)


def _point_tuple(value: object) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        return float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None


def _segment_tuple(value: object) -> tuple[tuple[float, float], tuple[float, float]] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    p0 = _point_tuple(value[0])
    p1 = _point_tuple(value[1])
    if p0 is None or p1 is None:
        return None
    return p0, p1


def _center_points_from_measurement(measurement: dict) -> list[tuple[float, float]]:
    raw_centers = measurement.get("center_points")
    points: list[tuple[float, float]] = []
    if isinstance(raw_centers, list):
        for point in raw_centers:
            parsed = _point_tuple(point)
            if parsed is not None:
                points.append(parsed)
    return points


def _offset_center_distance_dimension(
    measurement: dict,
    segment: tuple[tuple[float, float], tuple[float, float]],
    index: int,
) -> tuple[
    tuple[tuple[float, float], tuple[float, float]],
    list[tuple[tuple[float, float], tuple[float, float]]],
    tuple[float, float],
]:
    centers = _center_points_from_measurement(measurement)
    p0, p1 = segment
    if len(centers) >= 2:
        c0, c1 = centers[0], centers[1]
    else:
        c0, c1 = p0, p1
    mode = str(measurement.get("distance_mode", "vertical") or "vertical").strip().lower()
    offset = 34.0 + float(index) * 46.0
    if mode == "horizontal":
        anchor_y = max(float(c0[1]), float(c1[1]), float(p0[1]), float(p1[1])) + offset
        shifted = ((float(c0[0]), anchor_y), (float(c1[0]), anchor_y))
        leaders = [((float(c0[0]), float(c0[1])), shifted[0]), ((float(c1[0]), float(c1[1])), shifted[1])]
        return shifted, leaders, ((float(c0[0]) + float(c1[0])) * 0.5, anchor_y + 20.0)
    if mode == "euclidean":
        dx = float(c1[0]) - float(c0[0])
        dy = float(c1[1]) - float(c0[1])
        length = max(1.0, float((dx * dx + dy * dy) ** 0.5))
        nx = -dy / length
        ny = dx / length
        shifted = (
            (float(c0[0]) + nx * offset, float(c0[1]) + ny * offset),
            (float(c1[0]) + nx * offset, float(c1[1]) + ny * offset),
        )
        leaders = [((float(c0[0]), float(c0[1])), shifted[0]), ((float(c1[0]), float(c1[1])), shifted[1])]
        return shifted, leaders, (
            (shifted[0][0] + shifted[1][0]) * 0.5 + nx * 18.0,
            (shifted[0][1] + shifted[1][1]) * 0.5 + ny * 18.0,
        )
    anchor_x = max(float(c0[0]), float(c1[0]), float(p0[0]), float(p1[0])) + offset
    shifted = ((anchor_x, float(c0[1])), (anchor_x, float(c1[1])))
    leaders = [((float(c0[0]), float(c0[1])), shifted[0]), ((float(c1[0]), float(c1[1])), shifted[1])]
    return shifted, leaders, (anchor_x + 44.0, (float(c0[1]) + float(c1[1])) * 0.5)


def _draw_runtime_measurements(
    painter: QtGui.QPainter,
    source: str | RuntimePreviewFrame,
    source_size: QtCore.QSize,
    *,
    display_size: QtCore.QSize | None = None,
) -> None:
    overlay_scale = _runtime_measurement_overlay_scale(source_size, display_size)
    center_distance_index = 0
    occupied_pin_label_boxes: list[QtCore.QRectF] = []
    for measurement in _runtime_source_measurements(source):
        measurement_type = str(measurement.get("type", "") or "").strip()
        pred = str(measurement.get("pred", "") or "").strip().upper()
        color = QtGui.QColor("#22c55e" if pred == "OK" else "#ff4040" if pred == "NG" else "#f97316")
        if measurement_type == "multi_pin_tip_height":
            reference_segment = _segment_tuple(
                measurement.get("reference_line_segment", measurement.get("line_segment"))
            )
            if reference_segment is not None:
                _draw_runtime_segment(
                    painter,
                    reference_segment,
                    QtGui.QColor("#40c4ff"),
                    overlay_scale=max(1.0, overlay_scale * 0.65),
                )

            def draw_tip_group(key: str, marker_color: QtGui.QColor) -> bool:
                raw_points = measurement.get(key)
                points = []
                if isinstance(raw_points, list):
                    for raw_point in raw_points:
                        parsed = _point_tuple(raw_point)
                        if parsed is not None:
                            points.append(parsed)
                if not points:
                    return False
                _draw_runtime_crosshairs(
                    painter,
                    points,
                    marker_color,
                    overlay_scale=overlay_scale,
                )
                return True

            has_judged_points = draw_tip_group("in_spec_points", QtGui.QColor("#facc15"))
            has_judged_points = draw_tip_group("out_of_spec_points", QtGui.QColor("#ff4040")) or has_judged_points
            if not has_judged_points:
                draw_tip_group("center_points", QtGui.QColor("#facc15"))
            height_enabled = bool(measurement.get("height_check_enabled", True))
            spacing_enabled = bool(measurement.get("spacing_check_enabled", False))
            raw_pin_results = measurement.get("pin_results")
            if height_enabled and isinstance(raw_pin_results, list):
                for fallback_index, pin_result in enumerate(raw_pin_results, start=1):
                    if not isinstance(pin_result, dict):
                        continue
                    point = _point_tuple(pin_result.get("point"))
                    if point is None:
                        continue
                    try:
                        distance = float(pin_result.get("distance"))
                    except (TypeError, ValueError):
                        continue
                    index = int(pin_result.get("index", fallback_index) or fallback_index)
                    unit = str(pin_result.get("unit", measurement.get("unit", "px")) or "px")
                    precision = 3 if unit.lower() == "mm" else 1
                    pin_pred = str(pin_result.get("pred", "") or "").strip().upper()
                    _draw_runtime_pin_label(
                        painter,
                        point,
                        f"P{index}: {distance:.{precision}f}{unit}",
                        QtGui.QColor("#ff4040" if pin_pred == "NG" else "#facc15"),
                        overlay_scale=overlay_scale,
                        source_size=source_size,
                        occupied_boxes=occupied_pin_label_boxes,
                    )
            raw_spacing_results = measurement.get("spacing_results")
            if spacing_enabled and isinstance(raw_spacing_results, list):
                for fallback_index, spacing_result in enumerate(raw_spacing_results, start=1):
                    if not isinstance(spacing_result, dict):
                        continue
                    point_a = _point_tuple(spacing_result.get("point_a"))
                    point_b = _point_tuple(spacing_result.get("point_b"))
                    if point_a is None or point_b is None:
                        continue
                    try:
                        distance = float(spacing_result.get("distance"))
                    except (TypeError, ValueError):
                        continue
                    index = int(spacing_result.get("index", fallback_index) or fallback_index)
                    unit = str(spacing_result.get("unit", measurement.get("unit", "px")) or "px")
                    precision = 3 if unit.lower() == "mm" else 1
                    gap_pred = str(spacing_result.get("pred", "") or "").strip().upper()
                    gap_color = QtGui.QColor("#ff4040" if gap_pred == "NG" else "#22c55e")
                    _draw_runtime_segment(
                        painter,
                        (point_a, point_b),
                        gap_color,
                        overlay_scale=max(1.0, overlay_scale * 0.45),
                    )
                    midpoint = (
                        (float(point_a[0]) + float(point_b[0])) * 0.5,
                        (float(point_a[1]) + float(point_b[1])) * 0.5,
                    )
                    _draw_runtime_pin_label(
                        painter,
                        midpoint,
                        f"P{index}-P{index + 1}: {distance:.{precision}f}{unit}",
                        gap_color,
                        overlay_scale=overlay_scale,
                        source_size=source_size,
                        occupied_boxes=occupied_pin_label_boxes,
                    )
            continue
        if measurement_type in {"pin_center_distance", "bright_block_y_distance", "bright_block_center", "pin_tip_point"}:
            dimension_segment = _segment_tuple(measurement.get("dimension_segment"))
            if dimension_segment is not None:
                _draw_runtime_segment(painter, dimension_segment, color, overlay_scale=overlay_scale)
            raw_centers = measurement.get("center_points")
            center_points = []
            if isinstance(raw_centers, list):
                for point in raw_centers:
                    parsed = _point_tuple(point)
                    if parsed is not None:
                        center_points.append(parsed)
            if center_points:
                if measurement_type == "pin_tip_point":
                    _draw_runtime_crosshairs(
                        painter,
                        center_points,
                        QtGui.QColor("#facc15"),
                        overlay_scale=overlay_scale,
                    )
                else:
                    _draw_runtime_points(
                        painter,
                        center_points,
                        QtGui.QColor("#facc15"),
                        overlay_scale=overlay_scale,
                    )
            continue
        if measurement_type in {"line_distance", "line_distance_ref_normal", "baseline_axis_width", "center_distance", "point_line_distance"}:
            if measurement_type == "baseline_axis_width":
                reference_segment = _segment_tuple(measurement.get("reference_line_segment"))
                if reference_segment is not None:
                    _draw_runtime_segment(
                        painter,
                        reference_segment,
                        QtGui.QColor("#40c4ff"),
                        overlay_scale=max(1.0, overlay_scale * 0.65),
                    )
            segment_a = _segment_tuple(measurement.get("line_a_segment"))
            if segment_a is None:
                line_a = measurement.get("line_a")
                if isinstance(line_a, dict):
                    segment_a = _segment_tuple(line_a.get("line_segment"))
            if segment_a is not None:
                _draw_runtime_segment(painter, segment_a, color, overlay_scale=overlay_scale)
            segment_b = _segment_tuple(measurement.get("line_b_segment"))
            if segment_b is None:
                line_b = measurement.get("line_b")
                if isinstance(line_b, dict):
                    segment_b = _segment_tuple(line_b.get("line_segment"))
            if segment_b is not None:
                _draw_runtime_segment(painter, segment_b, color, overlay_scale=overlay_scale)
            dimension_segment = _segment_tuple(measurement.get("dimension_segment"))
            if dimension_segment is not None:
                text_pos = None
                if measurement_type == "center_distance":
                    if pred != "NG":
                        color = _RUNTIME_CENTER_DISTANCE_OK_COLORS[
                            center_distance_index % len(_RUNTIME_CENTER_DISTANCE_OK_COLORS)
                        ]
                    dimension_segment, leaders, text_pos = _offset_center_distance_dimension(
                        measurement,
                        dimension_segment,
                        center_distance_index,
                    )
                    center_distance_index += 1
                    for leader in leaders:
                        _draw_runtime_segment(painter, leader, color, overlay_scale=max(1.0, overlay_scale * 0.45))
                _draw_runtime_dimension(
                    painter,
                    dimension_segment,
                    color,
                    str(measurement.get("label", "") or ""),
                    overlay_scale=overlay_scale,
                    text_pos=text_pos,
                )
            center_points = _center_points_from_measurement(measurement)
            if center_points:
                if measurement_type == "point_line_distance":
                    _draw_runtime_crosshairs(
                        painter,
                        center_points,
                        QtGui.QColor("#facc15"),
                        overlay_scale=overlay_scale,
                    )
                else:
                    _draw_runtime_points(
                        painter,
                        center_points,
                        QtGui.QColor("#facc15"),
                        overlay_scale=overlay_scale,
                    )
            continue
        segment = _segment_tuple(measurement.get("line_segment"))
        if segment is not None:
            _draw_runtime_segment(painter, segment, color, overlay_scale=overlay_scale)


def _runtime_measurement_overlay_scale(
    source_size: QtCore.QSize,
    display_size: QtCore.QSize | None,
) -> float:
    source_w = max(1.0, float(source_size.width()))
    source_h = max(1.0, float(source_size.height()))
    if display_size is not None and display_size.width() > 0 and display_size.height() > 0:
        display_scale = min(float(display_size.width()) / source_w, float(display_size.height()) / source_h)
        if display_scale > 0:
            return max(1.0, min(12.0, 1.0 / display_scale))
    return max(1.0, min(8.0, max(source_w / 700.0, source_h / 500.0)))


def _draw_runtime_segment(
    painter: QtGui.QPainter,
    segment: tuple[tuple[float, float], tuple[float, float]],
    color: QtGui.QColor,
    *,
    overlay_scale: float = 1.0,
) -> None:
    pen = QtGui.QPen(color)
    pen.setWidthF(max(3.0, 3.0 * float(overlay_scale)))
    pen.setStyle(QtCore.Qt.SolidLine)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.NoBrush)
    (x0, y0), (x1, y1) = segment
    painter.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))


def _draw_runtime_points(
    painter: QtGui.QPainter,
    points: list[tuple[float, float]],
    color: QtGui.QColor,
    *,
    overlay_scale: float = 1.0,
) -> None:
    radius = max(4.0, 4.0 * float(overlay_scale))
    pen = QtGui.QPen(color)
    pen.setWidthF(max(2.0, 2.0 * float(overlay_scale)))
    painter.setPen(pen)
    painter.setBrush(QtGui.QBrush(color))
    for x, y in points:
        painter.drawEllipse(QtCore.QPointF(float(x), float(y)), radius, radius)


def _draw_runtime_crosshairs(
    painter: QtGui.QPainter,
    points: list[tuple[float, float]],
    color: QtGui.QColor,
    *,
    overlay_scale: float = 1.0,
) -> None:
    scale = max(1.0, float(overlay_scale))
    arm = 7.0 * scale
    pen = QtGui.QPen(color)
    pen.setWidthF(1.25 * scale)
    pen.setCapStyle(QtCore.Qt.FlatCap)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.NoBrush)
    for x, y in points:
        px = float(x)
        py = float(y)
        painter.drawLine(QtCore.QPointF(px - arm, py), QtCore.QPointF(px + arm, py))
        painter.drawLine(QtCore.QPointF(px, py - arm), QtCore.QPointF(px, py + arm))


def _draw_runtime_pin_label(
    painter: QtGui.QPainter,
    point: tuple[float, float],
    text: str,
    color: QtGui.QColor,
    *,
    overlay_scale: float = 1.0,
    source_size: QtCore.QSize | None = None,
    occupied_boxes: list[QtCore.QRectF] | None = None,
) -> QtCore.QRectF:
    scale = max(1.0, float(overlay_scale))
    painter.save()
    font = painter.font()
    font.setPixelSize(max(10, int(round(10.0 * scale))))
    font.setBold(False)
    painter.setFont(font)
    metrics = QtGui.QFontMetrics(font)
    text_rect = metrics.boundingRect(str(text))
    padding_x = 4.0 * scale
    padding_y = 2.0 * scale
    box_size = QtCore.QSizeF(
        text_rect.width() + padding_x * 2.0,
        text_rect.height() + padding_y * 2.0,
    )
    if source_size is None:
        device = painter.device()
        source_size = QtCore.QSize(
            int(device.width()) if device is not None else 0,
            int(device.height()) if device is not None else 0,
        )
    box = _runtime_pin_label_box(
        point,
        box_size,
        source_size,
        overlay_scale=scale,
        occupied_boxes=occupied_boxes,
    )
    painter.setPen(QtCore.Qt.NoPen)
    painter.setBrush(QtGui.QBrush(QtGui.QColor(0, 0, 0, 180)))
    painter.drawRoundedRect(box, 3.0 * scale, 3.0 * scale)
    painter.setPen(QtGui.QPen(color))
    painter.drawText(box, QtCore.Qt.AlignCenter, str(text))
    painter.restore()
    if occupied_boxes is not None:
        occupied_boxes.append(QtCore.QRectF(box))
    return box


def _runtime_pin_label_box(
    point: tuple[float, float],
    box_size: QtCore.QSizeF,
    source_size: QtCore.QSize,
    *,
    overlay_scale: float = 1.0,
    occupied_boxes: list[QtCore.QRectF] | None = None,
) -> QtCore.QRectF:
    """Place a runtime pin label inside the image without covering prior labels."""

    scale = max(1.0, float(overlay_scale))
    image_width = max(1.0, float(source_size.width()))
    image_height = max(1.0, float(source_size.height()))
    margin = min(2.0 * scale, image_width * 0.02, image_height * 0.02)
    width = min(max(1.0, float(box_size.width())), max(1.0, image_width - margin * 2.0))
    height = min(max(1.0, float(box_size.height())), max(1.0, image_height - margin * 2.0))
    anchor_x = float(point[0])
    anchor_y = float(point[1])
    left = max(margin, min(anchor_x - width / 2.0, image_width - margin - width))
    gap = 12.0 * scale
    row_step = height + 4.0 * scale
    collision_padding = 2.0 * scale
    occupied = list(occupied_boxes or [])
    candidates: list[QtCore.QRectF] = []
    max_rows = max(1, min(200, int(image_height / max(1.0, row_step)) + 2))

    for row in range(max_rows):
        below_top = anchor_y + gap + float(row) * row_step
        above_top = anchor_y - gap - height - float(row) * row_step
        for top in (below_top, above_top):
            if top < margin or top + height > image_height - margin:
                continue
            candidate = QtCore.QRectF(left, top, width, height)
            candidates.append(candidate)
            padded = candidate.adjusted(
                -collision_padding,
                -collision_padding,
                collision_padding,
                collision_padding,
            )
            if not any(padded.intersects(existing) for existing in occupied):
                return candidate

    if candidates:
        return min(
            candidates,
            key=lambda candidate: sum(
                max(0.0, candidate.intersected(existing).width())
                * max(0.0, candidate.intersected(existing).height())
                for existing in occupied
            ),
        )

    top = max(margin, min(anchor_y + gap, image_height - margin - height))
    return QtCore.QRectF(left, top, width, height)


def _draw_runtime_dimension(
    painter: QtGui.QPainter,
    segment: tuple[tuple[float, float], tuple[float, float]],
    color: QtGui.QColor,
    text: str,
    *,
    overlay_scale: float = 1.0,
    text_pos: tuple[float, float] | None = None,
) -> None:
    (x0, y0), (x1, y1) = segment
    scale = max(1.0, float(overlay_scale))
    painter.setPen(QtGui.QPen(color, max(3.0, 3.0 * scale), QtCore.Qt.SolidLine))
    painter.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))

    dx = x1 - x0
    dy = y1 - y0
    length = max(1.0, float((dx * dx + dy * dy) ** 0.5))
    ux = dx / length
    uy = dy / length
    nx = -uy
    ny = ux
    head = max(12.0 * scale, min(24.0 * scale, length * 0.2))
    painter.setBrush(QtGui.QBrush(color))
    for x, y, sign in ((x0, y0, 1.0), (x1, y1, -1.0)):
        back_x = x + sign * ux * head
        back_y = y + sign * uy * head
        painter.drawPolygon(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(x, y),
                    QtCore.QPointF(back_x + nx * head * 0.45, back_y + ny * head * 0.45),
                    QtCore.QPointF(back_x - nx * head * 0.45, back_y - ny * head * 0.45),
                ]
            )
        )

    if not text:
        return
    if text_pos is None:
        tx = (x0 + x1) * 0.5 + nx * 16.0 * scale
        ty = (y0 + y1) * 0.5 + ny * 16.0 * scale
    else:
        tx = float(text_pos[0])
        ty = float(text_pos[1])
    font = painter.font()
    font.setPixelSize(max(18, int(round(18.0 * scale))))
    font.setBold(True)
    painter.setFont(font)
    metrics = QtGui.QFontMetrics(font)
    rect = metrics.boundingRect(text)
    box = QtCore.QRectF(
        tx - rect.width() / 2 - 7 * scale,
        ty - rect.height() / 2 - 5 * scale,
        rect.width() + 14 * scale,
        rect.height() + 10 * scale,
    )
    painter.setPen(QtCore.Qt.NoPen)
    painter.setBrush(QtGui.QBrush(QtGui.QColor(0, 0, 0, 180)))
    painter.drawRoundedRect(box, 4, 4)
    painter.setPen(QtGui.QPen(color))
    painter.drawText(box, QtCore.Qt.AlignCenter, text)


def _runtime_source_measurements(source: str | RuntimePreviewFrame) -> tuple[dict, ...]:
    if isinstance(source, RuntimePreviewFrame):
        return tuple(dict(item) for item in tuple(getattr(source, "measurements", ()) or ()) if isinstance(item, dict))
    path = str(source or "").strip()
    if not path:
        return ()
    return read_exported_runtime_preview_measurements(path)


def _runtime_source_shapes(source: str | RuntimePreviewFrame) -> tuple[RuntimePreviewShape, ...]:
    if isinstance(source, RuntimePreviewFrame):
        return tuple(source.roi_shapes or ())
    path = str(source or "").strip()
    if not path:
        return ()
    jpath = labelme_io.labelme_json_of_image(path)
    if not Path(jpath).exists():
        return ()
    shapes: list[RuntimePreviewShape] = []
    for shape in labelme_io.list_shapes_from_labelme(jpath):
        label = str(shape.get("label", "")).strip()
        if not label:
            continue
        points = []
        for point in shape.get("points", []):
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                points.append((float(point[0]), float(point[1])))
            except Exception:
                continue
        if not points:
            continue
        shapes.append(
            RuntimePreviewShape(
                label=label,
                shape_type=str(shape.get("shape_type", "rectangle") or "rectangle"),
                points=tuple(points),
            )
        )
    return tuple(shapes)


def _runtime_shape_xywh(shape: RuntimePreviewShape) -> tuple[float, float, float, float] | None:
    if not shape.points:
        return None
    xs = [float(point[0]) for point in shape.points]
    ys = [float(point[1]) for point in shape.points]
    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)
    width = x_max - x_min
    height = y_max - y_min
    if width <= 0.0 or height <= 0.0:
        return None
    return (x_min, y_min, width, height)


def _sorted_runtime_shape_labels(shapes: tuple[RuntimePreviewShape, ...]) -> list[str]:
    roi_labels = sorted(
        [shape.label for shape in shapes if str(shape.label).startswith("roi")],
        key=_runtime_shape_label_sort_key,
    )
    other_labels = [
        shape.label
        for shape in shapes
        if shape.label not in roi_labels and shape.label not in {"anchor", "roi", "anchor_mask"}
    ]
    return roi_labels + other_labels


def _runtime_shape_label_sort_key(name: str) -> tuple[int, int | str]:
    suffix = str(name or "")[3:]
    if suffix.isdigit():
        return (0, int(suffix))
    if name == "roi":
        return (0, 0)
    return (1, name)

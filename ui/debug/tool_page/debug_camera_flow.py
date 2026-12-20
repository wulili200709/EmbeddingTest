"""Debug camera workflow helpers for ToolPage."""

from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from typing import Iterator

from PySide6 import QtCore, QtWidgets

from infrastructure.camera_settings_store import CameraSettingsStore
from ui.debug.tool_page.debug_camera_runtime import (
    MAX_PENDING_SAVES,
    preview_service,
    FrameGrabService,
    HikCameraManager,
    HikCameraSettings,
)
from ui.i18n import tr


_DEBUG_CAMERA_LIGHT_OUTPUT_NAMES = tuple(f"light_cam{index}" for index in range(1, 4))


@contextmanager
def _temporary_debug_camera_light(io_controller, light_index: int, *, shared=False) -> Iterator[None]:
    """Select one capture light, then restore every camera light to its prior state."""
    outputs = ("light_cam1",) if shared else _DEBUG_CAMERA_LIGHT_OUTPUT_NAMES
    previous_states = {
        name: bool(io_controller.read_output(name))
        for name in outputs
    }
    try:
        io_controller.set_outputs(
            {
                name: index == int(light_index)
                for index, name in enumerate(outputs, start=1)
            }
        )
        yield
    finally:
        io_controller.set_outputs(previous_states)


def _require_debug_camera_param_permission(self) -> bool:
    require_permission = getattr(self.window(), "_require_permission", None)
    if callable(require_permission):
        return bool(require_permission("camera.edit_params", "修改相机参数"))
    return True


def _on_debug_camera_param_editing_finished(self) -> None:
    if self._debug_camera_block_spin_apply:
        return
    if not _require_debug_camera_param_permission(self):
        self._load_saved_debug_camera_settings_to_ui(self._selected_debug_camera_serial())
        return
    serial = self._selected_debug_camera_serial()
    payload = self._debug_camera_settings_payload_from_ui()
    if self._debug_camera_device() is None:
        if serial:
            self._save_debug_camera_settings(serial, payload)
            self.cameraSettingsApplied.emit(serial, payload)
        return
    self._apply_debug_camera_settings(quiet=True)
    serial = self._selected_debug_camera_serial()
    if serial:
        self.cameraSettingsApplied.emit(serial, self._debug_camera_settings_payload_from_ui())


def _on_debug_camera_trigger_activated(self, _index: int) -> None:
    if self._debug_camera_block_spin_apply:
        return
    if not _require_debug_camera_param_permission(self):
        self._load_saved_debug_camera_settings_to_ui(self._selected_debug_camera_serial())
        return
    serial = self._selected_debug_camera_serial()
    payload = self._debug_camera_settings_payload_from_ui()
    if self._debug_camera_device() is None:
        if serial:
            self._save_debug_camera_settings(serial, payload)
            self.cameraSettingsApplied.emit(serial, payload)
        return
    self._apply_debug_camera_settings(quiet=True)
    serial = self._selected_debug_camera_serial()
    if serial:
        self.cameraSettingsApplied.emit(serial, self._debug_camera_settings_payload_from_ui())


def _save_debug_camera_image(self) -> None:
    pixmap = self.view_debug_camera._pixmap
    if pixmap is None or pixmap.isNull():
        self.lbl_debug_camera_status.setText("Camera status: no image to save")
        return
    path, _ = QtWidgets.QFileDialog.getSaveFileName(
        self,
        tr("debug.save_image").strip(),
        "",
        "BMP (*.bmp);;PNG (*.png);;JPEG (*.jpg *.jpeg);;All Files (*)",
    )
    if path:
        if pixmap.save(path):
            self.lbl_debug_camera_status.setText(f"Camera status: image saved to {path}")
        else:
            self.lbl_debug_camera_status.setText("Camera status: failed to save image")


def _toggle_debug_camera_preview(self, checked: bool) -> None:
    if checked:
        self._start_debug_camera_preview()
        return
    self._stop_debug_camera_preview()


class _DebugPreview:
    """Present frames from the same worker used for dual-axis teaching."""

    def __init__(self, page):
        self.page = page
        self.service = preview_service(page)
        self.live = False
        self.future = None
        self.shot = None
        self.connecting = None
        self.saves = {}
        self.timer = QtCore.QTimer(page)
        self.timer.setInterval(35)
        self.timer.timeout.connect(self.tick)

    def connect(self, role, physical_role, serial, channel):
        page = self.page
        self.connecting = (role, physical_role, serial, page.session.product_dir)
        self.future = self.service.connect(
            page._debug_frame_grab_service, page._camera_settings_store,
            physical_role, serial, debug=True, channel=channel,
        )
        page.camera_debug_page.setEnabled(False)
        page._set_debug_camera_status(f"正在连接 {serial}…")
        self.timer.start()

    def finish_connect(self, *, cancel=False):
        page = self.page
        role, physical_role, serial, product_dir = self.connecting
        future = self.future
        self.future = self.connecting = None
        page.camera_debug_page.setEnabled(True)
        try:
            camera, _ = future.result()
            if (cancel or product_dir != page.session.product_dir
                    or role != page._selected_debug_camera_role()
                    or serial != page._selected_debug_camera_serial()):
                camera.close_all()
                page._set_debug_camera_status("已取消相机连接")
                return
            page._save_debug_role_binding(role, serial)
            page._refresh_debug_camera_settings()
        except Exception as exc:
            page._set_debug_camera_status(f"连接失败 · {exc}")
            page._set_debug_preview_placeholder("相机连接失败，请检查设备后重试")
            return
        page._set_debug_preview_placeholder("相机已连接，可实时预览或拍照")
        page._set_debug_camera_status(f"已连接 {role} · 物理相机 {physical_role} · {serial}")
        page.debugCameraConnected.emit(physical_role, serial)

    def snap(self, grab, role, training):
        if self.shot or len(self.saves) >= MAX_PENDING_SAVES:
            return
        directory = Path(self.page.session.product_dir) / "debug_capture"
        # A pending live frame needs no display. The serial queue finishes it first.
        self.shot = (role, training)
        self.future = self.service.frame(grab, role=role, directory=directory)
        self.page.btn_debug_grab_once.setEnabled(False)
        self.page.btn_debug_grab_train.setEnabled(False)
        self.timer.start()

    def collect_frame(self, *, display):
        future, shot = self.future, self.shot
        self.future = self.shot = None
        role, training = shot or (None, False)
        try:
            image, path, save = future.result()
        except Exception as exc:
            self.page._set_debug_camera_status(f"取图失败 · {exc}")
            return
        if save is not None:
            self.saves[save] = (path, training)
        if display and (role is None or role == self.page._selected_debug_camera_role()):
            self.page._show_debug_preview_image(image)
            if save is not None:
                self.page._set_debug_camera_status(f"{role} 已取图，正在保存…")

    def collect_saves(self, *, wait=False):
        saved = {}
        for save, (path, training) in tuple(self.saves.items()):
            if not wait and not save.done():
                continue
            del self.saves[save]
            role, state, message = self.service.finish_save(self.page, save, path, training=training)
            self.page._set_debug_camera_status(message)
            self.page.lbl_status.setText(f"{state} · {path.name}")
            self.page.lbl_status.setToolTip(message)
            if role:
                saved[role] = (str(path), training)
        if saved:
            self.page._refresh_lists()
            latest = saved.get(self.page.current_camera_role())
            if latest and not wait:
                self.page.sample_list_controller.show_capture(latest[0], training=latest[1])
        ready = not self.shot and len(self.saves) < MAX_PENDING_SAVES
        self.page.btn_debug_grab_once.setEnabled(ready)
        self.page.btn_debug_grab_train.setEnabled(ready)

    def tick(self):
        if self.future is not None and self.future.done():
            if self.connecting:
                self.finish_connect()
            else:
                self.collect_frame(display=True)
        self.collect_saves()
        if self.live and self.future is None:
            camera = self.page._debug_frame_grab_service
            self.future = self.service.frame(partial(camera.capture_once, "debug", timeout_ms=300))
        if self.future is None and not self.saves:
            self.timer.stop()

    def stop(self):
        self.live = False
        if self.connecting:
            self.finish_connect(cancel=True)
        elif self.future is not None:
            self.collect_frame(display=False)
        self.collect_saves()
        if not self.saves:
            self.timer.stop()


def _preview(page):
    if page._debug_preview is None:
        page._debug_preview = _DebugPreview(page)
    return page._debug_preview


def _start_debug_camera_preview(self) -> None:
    if self._debug_camera_device() is None:
        self._set_debug_preview_running(False)
        QtWidgets.QMessageBox.information(self, "Camera Debug", "Connect the debug camera first")
        return
    preview = _preview(self)
    preview.live = True
    self._set_debug_preview_running(True)
    self._set_debug_preview_placeholder("Starting live preview...")
    self._set_debug_camera_status("Live preview running")
    preview.timer.start()
    preview.tick()


def _stop_debug_camera_preview(self, *, clear_view: bool = True) -> None:
    if self._debug_preview is not None:
        self._debug_preview.stop()
    device = self._debug_camera_device()
    if device is not None:
        try:
            device.stop_grabbing()
        except Exception:
            pass
    self._set_debug_preview_running(False)
    if clear_view:
        self._set_debug_preview_placeholder(tr("debug.preview_closed"))


def _set_debug_camera_status(self, message: str) -> None:
    self.lbl_debug_camera_status.setText(f"Camera status: {message}")
    self.lbl_debug_camera_status.setToolTip(message)


def _ensure_debug_camera_services(self) -> bool:
    if FrameGrabService is None or HikCameraManager is None or HikCameraSettings is None:
        QtWidgets.QMessageBox.warning(self, "Camera Debug", "Hik camera debug service is unavailable in the current environment")
        self._set_debug_camera_status("Service unavailable")
        return False
    if self._debug_camera_manager is None:
        self._debug_camera_manager = HikCameraManager()
        self._debug_frame_grab_service = FrameGrabService(self._debug_camera_manager)
    return True


def _refresh_debug_camera_list(self) -> None:
    if not self._ensure_debug_camera_services():
        return
    current_serial = str(self.cmb_debug_camera.currentData() or "").strip()
    preferred_serial = str(
        self._load_debug_role_binding(self._selected_debug_camera_role()) or ""
    ).strip()
    try:
        infos = self._debug_camera_manager.enumerate_cameras()
    except Exception as exc:
        QtWidgets.QMessageBox.warning(self, "Camera Debug", f"Failed to scan cameras: {exc}")
        self._set_debug_camera_status(f"Scan failed: {exc}")
        return
    self._debug_camera_infos = list(infos)
    self.cmb_debug_camera.blockSignals(True)
    try:
        self.cmb_debug_camera.clear()
        for info in infos:
            label = f"{info.serial_number} / {info.model_name or 'UnknownModel'} / {info.transport_layer}"
            self.cmb_debug_camera.addItem(label, info.serial_number)
        if preferred_serial or CameraSettingsStore().device_bindings() is not None:
            # Do not substitute the first enumerated camera for an offline or empty slot.
            self.cmb_debug_camera.setCurrentIndex(
                self.cmb_debug_camera.findData(preferred_serial) if preferred_serial else -1
            )
        elif current_serial:
            index = self.cmb_debug_camera.findData(current_serial)
            if index >= 0:
                self.cmb_debug_camera.setCurrentIndex(index)
    finally:
        self.cmb_debug_camera.blockSignals(False)
    self._refresh_debug_camera_info()
    self._load_saved_debug_camera_settings_to_ui(self._selected_debug_camera_serial())
    self._set_debug_camera_status(f"Scanned {len(infos)} camera(s)")


def _on_debug_camera_role_changed(self) -> None:
    self._set_current_camera_role(self._selected_debug_camera_role(), sync_debug_role=False)
    connected_serial = str(getattr(self._debug_camera_device(), "serial_number", "") or "").strip()
    self._refresh_debug_role_status()
    self._apply_debug_role_binding_to_camera_combo()
    self._refresh_debug_camera_info()
    self._load_saved_debug_camera_settings_to_ui(self._selected_debug_camera_serial())
    selected_serial = self._selected_debug_camera_serial()
    if connected_serial and connected_serial != selected_serial:
        self._disconnect_debug_camera()
        self._set_debug_camera_status(f"Switched to {self._selected_debug_camera_role()}, reconnect required")


def _on_debug_camera_selected(self) -> None:
    self._refresh_debug_camera_info()
    serial = self._selected_debug_camera_serial()
    if serial:
        self._save_debug_role_binding(self._selected_debug_camera_role(), serial)
    self._load_saved_debug_camera_settings_to_ui(serial)


def _refresh_debug_camera_info(self) -> None:
    info = self._selected_debug_camera_info()
    if info is None:
        self.lbl_debug_camera_info.setText(f"{tr('debug.camera_info')} -")
        self._refresh_debug_role_status()
        return
    self.lbl_debug_camera_info.setText(
        f"{tr('debug.camera_info')} "
        + f"Serial={info.serial_number}  "
        + f"Model={info.model_name or '-'}  "
        + f"Name={info.user_defined_name or '-'}  "
        + f"Vendor={info.manufacturer_name or '-'}  "
        + f"Transport={info.transport_layer}"
    )
    self._refresh_debug_role_status()


def _connect_debug_camera(self) -> None:
    require_permission = getattr(self.window(), "_require_permission", None)
    if callable(require_permission) and not require_permission("runtime.connect_camera", "连接调试相机"):
        return
    if not self._ensure_debug_camera_services():
        return
    serial = self._selected_debug_camera_serial()
    if not serial:
        QtWidgets.QMessageBox.information(self, "Camera Debug", "Scan and select a camera first")
        return
    role = self._selected_debug_camera_role()
    physical_role = self._debug_physical_camera_role(role)
    channel = self._debug_capture_channel_for_role(role)
    self._stop_debug_camera_preview()
    self.debugCameraConnectRequested.emit(serial)
    _preview(self).connect(role, physical_role, serial, channel)


def _disconnect_debug_camera_requested(self) -> None:
    require_permission = getattr(self.window(), "_require_permission", None)
    if callable(require_permission) and not require_permission("runtime.connect_camera", "断开调试相机"):
        return
    self._disconnect_debug_camera()


def _disconnect_debug_camera(self) -> None:
    self._stop_debug_camera_preview()
    if self._debug_frame_grab_service is not None:
        try:
            self._debug_frame_grab_service.close_all()
        except Exception:
            pass
    if self._debug_camera_manager is not None:
        try:
            self._debug_camera_manager.close()
        except Exception:
            pass
    self._debug_camera_manager = None
    self._debug_frame_grab_service = None
    self.lbl_debug_camera_info.setText(f"{tr('debug.camera_info')} -")
    self._set_debug_preview_placeholder("Debug camera disconnected")
    self._set_debug_camera_status("Disconnected")
    self._refresh_debug_role_status()


def _refresh_debug_camera_settings(self) -> None:
    device = self._debug_camera_device()
    if device is None:
        return
    self._debug_camera_block_spin_apply = True
    try:
        try:
            exposure = float(device.get_float_value("ExposureTime"))
        except Exception:
            exposure = float(self.spin_debug_exposure.value())
        try:
            gain = float(device.get_float_value("Gain"))
        except Exception:
            gain = float(self.spin_debug_gain.value())
        try:
            digital_shift_enable = bool(device.get_bool_value("DigitalShiftEnable"))
        except Exception:
            digital_shift_enable = bool(self.chk_debug_digital_shift_enable.isChecked())
        try:
            digital_shift = float(device.get_float_value("DigitalShift"))
        except Exception:
            digital_shift = float(self.spin_debug_digital_shift.value())
        channel = self._debug_capture_channel_for_role()
        self.spin_debug_exposure.setValue(
            float(channel.get("exposure_time_us", exposure) or exposure)
            if channel
            else exposure
        )
        self.spin_debug_gain.setValue(
            float(channel.get("gain", gain) or gain)
            if channel
            else gain
        )
        self.chk_debug_digital_shift_enable.setChecked(digital_shift_enable)
        self.spin_debug_digital_shift.setValue(digital_shift)
        try:
            trigger_mode_int = int(device.get_int_value("TriggerMode"))
            self.cmb_debug_trigger_mode.setCurrentText(
                "software" if trigger_mode_int else "continuous"
            )
        except Exception:
            pass
        serial = getattr(device, "serial_number", self._selected_debug_camera_serial())
        if not channel:
            self._save_debug_camera_settings(
                serial,
                self._debug_camera_settings_payload_from_ui(),
            )
        self._save_debug_role_binding(
            self._selected_debug_camera_role(),
            serial,
        )
    finally:
        self._debug_camera_block_spin_apply = False


def _apply_debug_camera_settings(self, *, quiet: bool = False) -> bool:
    if not quiet and not _require_debug_camera_param_permission(self):
        return
    device = self._debug_camera_device()
    if device is None:
        if not quiet:
            QtWidgets.QMessageBox.information(self, "Camera Debug", "Connect the debug camera first")
        return False
    try:
        device.apply_settings(
            HikCameraSettings(
                trigger_mode=str(self.cmb_debug_trigger_mode.currentText() or "continuous"),
                exposure_time_us=float(self.spin_debug_exposure.value()),
                gain=float(self.spin_debug_gain.value()),
                digital_shift_enable=bool(self.chk_debug_digital_shift_enable.isChecked()),
                digital_shift=float(self.spin_debug_digital_shift.value()),
            )
        )
    except Exception as exc:
        QtWidgets.QMessageBox.critical(self, "Camera Debug", f"Failed to apply camera parameters: {exc}")
        return False
    serial = str(getattr(device, "serial_number", self._selected_debug_camera_serial()) or "").strip()
    payload = dict(self._debug_camera_settings_payload_from_ui())
    self._save_debug_camera_settings(serial, payload)
    self._save_debug_role_binding(self._selected_debug_camera_role(), serial)
    if not quiet:
        self.cameraSettingsApplied.emit(serial, payload)
    self._refresh_debug_camera_settings()
    self._set_debug_camera_status("Parameters written to camera" if quiet else "Camera parameters applied")
    return True


def _grab_debug_camera_once(self, *, training=False) -> None:
    if self._debug_frame_grab_service is None or "debug" not in self._debug_frame_grab_service.roles():
        QtWidgets.QMessageBox.information(self, "Camera Debug", "Connect the debug camera first")
        return
    role = self._selected_debug_camera_role()
    physical_role = self._debug_physical_camera_role(role)
    channel = self._debug_capture_channel_for_role(role)
    device = self._debug_camera_device()
    connected_serial = str(getattr(device, "serial_number", "") or "").strip()
    expected_serial = self._selected_debug_camera_serial()
    if expected_serial and connected_serial and connected_serial != expected_serial:
        QtWidgets.QMessageBox.information(
            self,
            "Camera Debug",
            f"{role} is mapped to physical {physical_role}; reconnect the mapped camera first",
        )
        self._set_debug_camera_status("Mapped physical camera changed; reconnect required")
        return
    if channel and not self._apply_debug_camera_settings(quiet=True):
        return

    light_index = None
    io_controller = getattr(self, "_debug_io_controller", None) or getattr(self, "_runtime_io_controller", None)
    shared = getattr(self.runtime_controller(), "io_profile", None) == "axis"
    if channel:
        if io_controller is None or not bool(getattr(io_controller, "is_open", False)):
            QtWidgets.QMessageBox.information(
                self,
                "Camera Debug",
                "Open the DI/DO debug connection first to capture with the mapped light source",
            )
            self._set_debug_camera_status("Mapped light source requires an open DI/DO connection")
            return
        light_index = 1 if shared else self._debug_capture_light_index(role)
    stable_delay_ms = max(0, int(float(channel.get("stable_delay_ms", 50) or 0))) if channel else 0
    camera = self._debug_frame_grab_service
    grab = partial(_capture_with_light, camera, io_controller, light_index, stable_delay_ms, shared)
    _preview(self).snap(grab, role, training)


def _capture_with_light(camera, io_controller, light_index, stable_delay_ms, shared):
    light = (_temporary_debug_camera_light(io_controller, light_index, shared=shared)
             if light_index is not None else nullcontext())
    with light:
        if light_index is not None and stable_delay_ms:
            time.sleep(stable_delay_ms / 1000.0)
        return camera.capture_once("debug", timeout_ms=1000)

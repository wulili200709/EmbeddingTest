import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtGui, QtWidgets

from application.runtime.axis_panel import AxisPanel
from application.runtime.controller import RuntimeController
from application.runtime.hardware import _on_foot_switch_rising
from devices.io_mapping import IoMapping
from devices.m56_servo import SimDrive
from services.manual_motion import AxisSettings, ManualMotion
from ui.axis_alarm_dialog import AxisAlarmDialog, open_axis_alarms
from services.camera import FrameGrabService, HikCameraSettings, HikFrame, PixelType_Gvsp_Mono8, PixelType_Gvsp_RGB8_Packed
from ui.debug.tool_page.sample_list_controller import SampleListController
from ui.manual_motion_dialog import ManualMotionDialog, open_manual_motion
from ui.debug.tool_page.debug_camera_runtime import MAX_PENDING_SAVES, _save_png


class ManualPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = patch("ui.manual_motion_dialog.writable_embedding_test_root", return_value=Path(tmp.name))
        root.start()
        self.addCleanup(root.stop)
        self.owner = QtWidgets.QMainWindow()
        self.addCleanup(self.owner.close)
        self.owner.session = SimpleNamespace(product_dir=tmp.name, current_product="Test")
        self.owner._require_permission = Mock(return_value=True)
        self.owner._has_permission = Mock(return_value=True)
        self.owner._audit_event = Mock()
        self.owner.tool_page = Mock(session=self.owner.session, train_files=[], _defer_initial_session_load=False)
        self.owner.tool_page.window.return_value = self.owner
        self.owner.tool_page.sample_list_controller = SampleListController(self.owner.tool_page)
        self.owner.tool_page.connected_debug_camera_serial.return_value = ""
        self.owner.runtime_page = Mock()
        self.owner.runtime_page.camera_serial.return_value = "SN1"
        self.owner._runtime_physical_camera_bindings = Mock(return_value={"cam1": "SN1"})
        self.owner.motion_bar = Mock()
        self.camera = Mock()
        self.camera.roles.return_value = ["cam1"]
        self.device = self.camera.get_device.return_value
        self.device.serial_number = "SN1"
        self.device.settings = HikCameraSettings(exposure_time_us=1000, gain=2)
        self.frame = HikFrame("demo", 32, 24, PixelType_Gvsp_Mono8, 1, 0, bytes(32 * 24))
        self.camera.capture_once.return_value = self.frame
        mapping = Path(__file__).resolve().parents[1] / "config/defaults/io_mapping_axis.json"
        self.io = Mock(is_open=True, mapping=IoMapping.from_json_file(mapping))
        store = Mock()
        store.load_for_role.return_value = dict(exposure_time_us=1000, gain=2, trigger_mode="continuous")
        store.load_capture_config.return_value = dict(capture_mode="flexible", capture_channels=[
            dict(role="cam1", physical_role="cam1", enabled=True, stable_delay_ms=0),
            dict(role="cam2", physical_role="cam1", light_output="DO_LIGHT_CAM2",
                 exposure_time_us=250, gain=4, enabled=True, stable_delay_ms=0),
            dict(role="cam3", enabled=False),
        ])
        self.runtime = self.owner.runtime_ctrl = SimpleNamespace(
            _trigger_lock=threading.RLock(), _trigger_future=None, _busy=False,
            _frame_grab_service=self.camera, _camera_settings_store=store, _io_controller=self.io,
            _light_controller=Mock(), _update_status=Mock(),
            _manual_motion_active=False, _axis_stop_requested=threading.Event(),
            io_profile="axis", logAppended=Mock(), _panelStart=Mock(), _footSwitchPressed=Mock(),
            _run_trigger=Mock(), _inspect_frame=Mock(), disconnect=Mock())
        self.panel = self.runtime._di_poller = self.runtime._axis_panel = AxisPanel(self.runtime, self.io)
        self.panel.armed = True

    def open_dialog(self):
        self.dialog = ManualMotionDialog(self.owner)
        self.dialog.show()
        self.app.processEvents()
        self.addCleanup(self.close_dialog)
        return self.dialog.preview

    def close_dialog(self):
        if not self.dialog.closed:
            self.dialog.close()
            self.until(lambda: self.dialog.closed)

    def until(self, check):
        deadline = time.monotonic() + 4
        while not check() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertTrue(check())

    def test_monitoring_stays_connected_and_manual_mode_discards_start_requests(self):
        values = dict(machine_on=False, machine_off=False, safety_ok=True, curtain_clear=True)
        self.panel.poll(values, 0)
        self.panel.poll(dict(values, machine_on=True), .1)
        token = self.panel.pending
        self.assertIsNotNone(token)
        self.runtime._panelStart.reset_mock()

        def inspect_dialog(dialog):
            self.assertTrue(self.runtime._manual_motion_active)
            self.assertIs(self.runtime._di_poller, self.panel)
            self.assertTrue(self.panel.armed)
            self.panel.poll(values, .2)
            self.panel.poll(dict(values, machine_on=True), .3)
            self.panel.poll(dict(values, safety_ok=False), .4)
            self.assertFalse(self.panel.state.safety)
            self.runtime._panelStart.emit.assert_not_called()
            dialog.done(0)

        with patch.object(ManualMotionDialog, "exec", inspect_dialog):
            open_manual_motion(self.owner)
        self.assertFalse(self.runtime._manual_motion_active)
        self.panel.accept(token)
        self.assertFalse(self.panel.active)
        self.panel.poll(values, .5)
        self.panel.poll(dict(values, machine_on=True), .6)
        self.runtime._panelStart.emit.assert_called_once()
        self.runtime.disconnect.assert_not_called()
        self.io.close.assert_not_called()
        self.camera.close_all.assert_not_called()

    def test_running_or_unfinished_inspection_still_blocks_entry(self):
        with patch("ui.manual_motion_dialog.ManualMotionDialog") as dialog, \
                patch.object(QtWidgets.QMessageBox, "information") as warning:
            self.panel.active = True
            open_manual_motion(self.owner)
            self.panel.active = False
            self.runtime._busy = True
            open_manual_motion(self.owner)
            self.runtime._busy = False
            self.runtime._trigger_future = Future()
            open_manual_motion(self.owner)
            dialog.assert_not_called()
            self.assertEqual(warning.call_count, 3)
            self.assertFalse(self.runtime._manual_motion_active)

    def test_runtime_clear_does_not_enter_when_running_or_without_permission(self):
        self.runtime._axis_runtime_workspace = True
        with patch("ui.axis_alarm_dialog.AxisAlarmDialog") as dialog, \
                patch.object(QtWidgets.QMessageBox, "information") as blocked:
            self.panel.active = True
            open_axis_alarms(self.owner)
            self.assertEqual(blocked.call_count, 1)
            self.panel.active = False
            self.owner._require_permission.return_value = False
            open_axis_alarms(self.owner)
            dialog.assert_not_called()
            self.assertFalse(self.runtime._manual_motion_active)

    def test_runtime_clear_confirmation_and_intervening_pedal_or_start(self):
        self.runtime._axis_runtime_workspace = True
        ready = dict(machine_on=False, foot_switch=False, machine_off=False,
                     safety_ok=True, curtain_clear=True)
        self.io.board.read_di_word.return_value = (1 << 3) | (1 << 5) | (1 << 6)
        self.panel.poll(ready, 0)
        self.panel.poll(dict(ready, machine_on=True), .1)
        stale = self.panel.pending
        self.assertIsNotNone(stale)
        self.panel.poll(ready, .2)
        self.runtime._panelStart.reset_mock()
        drives = []
        def factory(host):
            drive = SimDrive(host)
            drives.append(drive)
            idle = drive.snapshot()
            al = 0x20000000 if host == "one" else 0x20002000
            drive.snapshot = Mock(return_value=replace(idle, al=al, sc=0x60004))
            drive.alarm_detail = Mock(return_value=1 << 24)
            drive.brake = Mock()
            def reset(code):
                drive.snapshot.return_value = idle
            drive.opcode = Mock(side_effect=reset)
            return drive
        self.runtime._axis_motion = ManualMotion(drive_factory=factory)
        def inspect(dialog):
            self.assertTrue(self.runtime._manual_motion_active)
            self.assertIsNone(self.panel.pending)
            dialog.future.result(timeout=2)
            dialog.poll()
            self.assertIn("轴1 · 电机堵转保护", dialog.status.text())
            self.assertIn("轴2 · 电机重载保护", dialog.status.text())
            self.assertFalse(dialog.confirm.isEnabled())
            for drive in drives:
                drive.opcode.assert_not_called()
            if action == "cancel":
                dialog.reject()
                return
            dialog.check.click()
            if action != "clear":
                self.panel.poll(dict(ready, **{action:True}), .3)
                self.panel.poll(ready, .4)
            dialog.confirm.click()
            dialog.future.exception(timeout=2)
            dialog.poll()
            self.assertIn("已读回确认" if action == "clear" else "清警未完成", dialog.status.text())
            dialog.reject()
        with patch("ui.axis_alarm_dialog.settings_for_runtime") as settings, \
                patch.object(AxisAlarmDialog, "exec", inspect), \
                patch.object(QtWidgets.QMessageBox, "warning", side_effect=AssertionError("unexpected error")):
            settings.return_value.automatic_mode.return_value = "servo"
            settings.return_value.axes.return_value = [AxisSettings(host=host, lower=-2, upper=2)
                                                       for host in ("one", "two")]
            for action in ("cancel", "foot_switch", "machine_on", "clear"):
                drives.clear()
                open_axis_alarms(self.owner)
                self.assertFalse(self.runtime._manual_motion_active)
                self.assertFalse(self.runtime._axis_motion.drives)
                self.assertEqual(len(drives), 2)
                for drive in drives:
                    drive.brake.assert_not_called()
                    if action == "clear":
                        drive.opcode.assert_called_once_with(0xBA)
                    else:
                        drive.opcode.assert_not_called()
                self.panel.accept(stale)
                self.assertFalse(self.panel.active)
                self.runtime._panelStart.emit.assert_not_called()
                self.runtime._run_trigger.assert_not_called()

    def test_legacy_pedal_not_queued_while_teaching(self):
        self.runtime._axis_panel = None
        self.runtime.io_profile = "legacy"
        poller = self.runtime._di_poller = Mock()
        event = SimpleNamespace(name="foot_switch")
        def press(dialog):
            _on_foot_switch_rising(self.runtime, event)
            dialog.done(0)
        with patch.object(ManualMotionDialog, "exec", press):
            open_manual_motion(self.owner)
        self.runtime._footSwitchPressed.emit.assert_not_called()
        poller.stop.assert_not_called()
        _on_foot_switch_rising(self.runtime, event)
        self.runtime._footSwitchPressed.emit.assert_called_once()

    def test_shared_camera_channel_exposure_light_and_close_restore(self):
        pane = self.open_dialog()
        self.dialog.points.selectRow(1)
        self.assertIn("DO3", pane.route.text())
        pane.light.click()
        self.until(lambda: pane.future is None)
        self.io.set_camera_light.assert_called_once_with(1, True)
        pane.snap.click()
        self.until(lambda: pane.future is None)
        self.camera.capture_once.assert_called_once_with("cam1", timeout_ms=1000)
        self.assertFalse(pane.view.pixmap().isNull())
        settings = self.device.apply_settings.call_args.args[0]
        self.assertEqual((settings.exposure_time_us, settings.gain), (250, 4))
        pane.live.click()
        self.until(lambda: self.camera.capture_once.call_count >= 3)
        self.device.apply_settings.assert_called_once()
        self.close_dialog()
        self.assertEqual(self.io.set_camera_light.call_args_list, [call(1, True), call(1, False)])
        self.device.apply_settings.assert_called_with(self.device.settings)
        self.runtime._run_trigger.assert_not_called()
        self.runtime._inspect_frame.assert_not_called()
        self.camera.close_all.assert_not_called()

    def test_single_grab_saves_original_pixels_per_logical_channel(self):
        product = Path(self.owner.session.product_dir) / "测试产品 1937974"
        product.mkdir()
        self.owner.session.product_dir = str(product)
        folder = product / "debug_capture"
        pane = self.open_dialog()
        self.dialog.points.selectRow(1)  # cam2 shares physical camera cam1.
        self.camera.capture_once.return_value = HikFrame(
            "demo", 2448, 2048, PixelType_Gvsp_RGB8_Packed, 2, 0,
            bytes([30, 65, 102]) * (2448 * 2048 - 1) + bytes([255, 12, 7]))
        pane.snap.click()
        self.until(lambda: pane.future is None and not pane.saves)
        saved, = folder.glob("cam2_debug_cam_*.png")
        image = QtGui.QImage(str(saved))
        self.assertEqual((image.width(), image.height()), (2448, 2048))
        self.assertEqual(image.pixelColor(0, 0).getRgb()[:3], (30, 65, 102))
        self.assertEqual(image.pixelColor(2447, 2047).getRgb()[:3], (255, 12, 7))
        self.assertIn(str(saved), self.dialog.log.toPlainText())
        self.assertIn("已加入 cam2 训练样本", pane.status.text())
        self.assertEqual(self.owner.tool_page.train_files, [str(saved)])
        self.owner.tool_page._clear_training_roi_review_state.assert_called_once_with("cam2")
        self.owner.tool_page._save_session.assert_called_once()
        self.camera.capture_once.return_value = self.frame
        pane.snap.click()
        self.until(lambda: pane.future is None and not pane.saves)
        self.assertEqual(len(list(folder.glob("cam2_debug_cam_*.png"))), 2)
        self.assertEqual(len(list(folder.iterdir())), 2)
        self.assertEqual(self.camera.capture_once.call_count, 2)
        self.runtime._run_trigger.assert_not_called()
        self.runtime._inspect_frame.assert_not_called()

    def prepare_tool_page(self, *, lite=True):
        from application import AlgorithmController, ProductSession
        from common.model_library import ModelLibrary
        from ui.debug.tool_page import ToolPage

        root = Path(self.owner.session.product_dir)
        session = self.owner.session = ProductSession(str(root / "products"))
        session.load()
        session.switch_product("Default")
        algo = AlgorithmController()
        algo.model_library = ModelLibrary(root / "library")
        page = self.owner.tool_page = ToolPage(session, algo, parent=self.owner, lite_mode=lite)
        self.addCleanup(page.close)
        page._defer_initial_session_load = False
        page.load_session()
        page.set_configured_camera_roles(["cam1", "cam2"])
        return page

    def prepare_camera_connection(self):
        page = self.prepare_tool_page(lite=False)
        self.addCleanup(page._cleanup_debug_hardware)
        page._debug_camera_manager = manager = Mock()
        page._debug_frame_grab_service = FrameGrabService(manager)
        manager.open_camera.return_value = self.device
        page._camera_settings_store = self.runtime._camera_settings_store
        page._selected_debug_camera_serial = Mock(return_value="SN1")
        page._selected_debug_camera_role = Mock(return_value="cam2")
        page._save_debug_role_binding = Mock()
        page._refresh_debug_camera_settings = Mock()
        return page, manager

    def test_camera_tool_connects_mapped_camera_on_shared_worker(self):
        page, manager = self.prepare_camera_connection()
        opened = []
        def open_camera(serial, settings):
            opened.append((serial, settings, threading.get_ident()))
            return self.device
        manager.open_camera.side_effect = open_camera
        connected = Mock()
        page.debugCameraConnected.connect(connected)
        page.btn_debug_connect_camera.click()
        self.assertFalse(page.camera_debug_page.isEnabled())
        self.until(lambda: page._debug_preview.connecting is None)
        self.assertTrue(page.camera_debug_page.isEnabled())
        self.assertIs(page._debug_camera_device(), self.device)
        serial, settings, thread_id = opened[0]
        self.assertNotEqual(thread_id, threading.get_ident())
        self.assertEqual((serial, settings.exposure_time_us, settings.gain), ("SN1", 250, 4))
        self.assertEqual(settings.trigger_mode, "continuous")
        connected.assert_called_once_with("cam1", "SN1")
        page._save_debug_role_binding.assert_called_once_with("cam2", "SN1")
        page.btn_debug_disconnect_camera.click()
        self.assertIsNone(page._debug_camera_device())

    def test_camera_tool_does_not_bind_camera_after_changing_product(self):
        page, manager = self.prepare_camera_connection()
        page.btn_debug_connect_camera.click()
        page.session.switch_product("Another")
        self.until(lambda: page._debug_preview.connecting is None)
        self.assertTrue(page.camera_debug_page.isEnabled())
        self.assertIsNone(page._debug_camera_device())
        self.device.close.assert_called_once()
        page._save_debug_role_binding.assert_not_called()

    def test_camera_tool_and_teaching_share_worker_writer_and_list_registration(self):
        page = self.prepare_tool_page(lite=False)
        self.addCleanup(page._cleanup_debug_hardware)
        self.runtime.io_profile = "legacy"
        page._debug_frame_grab_service = camera = Mock()
        camera.get_device.return_value = self.device
        camera.roles.return_value = ["debug"]
        thread_ids = []
        def capture(*args, **kwargs):
            thread_ids.append(threading.get_ident())
            return self.frame
        camera.capture_once.side_effect = self.camera.capture_once.side_effect = capture
        page.btn_debug_live_preview.click()
        self.until(lambda: camera.capture_once.call_count >= 2)
        page.btn_debug_live_preview.click()
        self.assertFalse(page.train_files or page.test_files)
        page.btn_debug_grab_once.click()
        self.until(lambda: len(page.test_files) == 1)
        self.assertEqual(page._current_sample_tab_kind(), "test")
        page.btn_debug_grab_train.click()
        self.until(lambda: len(page.train_files) == 1)
        self.assertEqual(page._current_sample_tab_kind(), "train")
        self.assertEqual(page._current_selected_path(), page.train_files[-1])
        pane = self.open_dialog()
        self.assertIs(pane.service, page._debug_preview.service)
        pane.snap.click()
        self.until(lambda: pane.future is None and not pane.saves)
        self.assertEqual(len(set(thread_ids)), 1)
        self.assertNotEqual(thread_ids[0], threading.get_ident())
        data = page.session.load_session()
        self.assertEqual(len(data.train_files), 2)
        self.assertEqual(len(data.test_files), 1)
        self.assertEqual(set(data.train_files + data.test_files), set(map(str, pane.capture_dir.glob("*.png"))))

    def test_camera_tool_axis_light_restores_only_shared_output_on_camera_failure(self):
        from ui.debug.tool_page.debug_camera_flow import _capture_with_light
        self.camera.capture_once.side_effect = TimeoutError("camera timeout")
        self.io.read_output.return_value = False
        with self.assertRaises(TimeoutError):
            _capture_with_light(self.camera, self.io, 1, 0, True)
        self.io.read_output.assert_called_once_with("light_cam1")
        self.assertEqual(self.io.set_outputs.call_args_list,
                         [call({"light_cam1": True}), call({"light_cam1": False})])

    def test_enter_channel_shows_latest_training_capture_and_survives_product_reload(self):
        page = self.prepare_tool_page()
        session = page.session
        page.tabs.setCurrentIndex(1)
        self.owner._switch_workspace = Mock()

        def capture(dialog):
            dialog.show()
            for row in (0, 1, 1):
                dialog.points.selectRow(row)
                pane = dialog.preview
                self.until(pane.snap.isEnabled)
                pane.snap.click()
                self.until(lambda: pane.future is None and not pane.saves)
                self.assertIn("已加入", pane.status.text())
            dialog.edit_channel()
            self.until(lambda: dialog.closed)

        with patch.object(ManualMotionDialog, "exec", capture), \
                patch.object(QtWidgets.QMessageBox, "warning") as warning:
            open_manual_motion(self.owner)
            warning.assert_not_called()
        self.owner._switch_workspace.assert_called_once_with("debug")
        files = sorted((Path(session.product_dir) / "debug_capture").glob("*.png"))
        self.assertEqual(len(files), 3)
        self.assertEqual(page.current_camera_role(), "cam2")
        self.assertEqual(page._current_sample_tab_kind(), "train")
        self.assertEqual(page.ok_list.count(), 2)
        self.assertEqual(page._current_selected_path(), str(files[-1]))
        self.assertEqual(page.canvas.image_path(), str(files[-1]))
        page.load_session()
        self.assertEqual(page.train_files, list(map(str, files)))
        self.assertEqual(page.test_files, [])
        self.assertEqual(page._sample_paths_for_kind("train", "cam1"), [str(files[0])])
        self.assertEqual(page._sample_paths_for_kind("train", "cam2"), list(map(str, files[1:])))

    def test_list_error_or_missing_permission_keeps_png_without_registering_it(self):
        pane = self.open_dialog()
        page = self.owner.tool_page
        self.owner._has_permission.return_value = False
        pane.snap.click()
        self.until(lambda: pane.future is None and not pane.saves)
        page._save_session.assert_not_called()
        self.assertIn("没有样本管理权限", self.dialog.log.toPlainText())
        self.owner._has_permission.return_value = True
        page._save_session.side_effect = OSError("session is read-only")
        pane.snap.click()
        self.until(lambda: pane.future is None and not pane.saves)
        self.assertIn("原图已保存，未加入训练样本", pane.status.text())
        self.assertIn("session is read-only", self.dialog.log.toPlainText())
        self.assertEqual(len(list(pane.capture_dir.glob("*.png"))), 2)
        self.assertEqual(page.train_files, [])
        self.assertFalse(pane.latest_training_paths)
        self.assertTrue(pane.snap.isEnabled())

    def test_slow_disk_allows_more_snapshots_and_light_cleanup_before_close(self):
        pane = self.open_dialog()
        self.dialog.points.selectRow(1)
        pane.light.click()
        self.until(lambda: pane.future is None)
        unblock = threading.Event()
        self.addCleanup(unblock.set)

        def slow_write(image, path):
            unblock.wait(3)
            _save_png(image, path)

        with patch("ui.debug.tool_page.debug_camera_runtime._save_png", side_effect=slow_write):
            for value in range(MAX_PENDING_SAVES):
                self.assertTrue(pane.snap.isEnabled())
                self.camera.capture_once.return_value = HikFrame(
                    "demo", 31, 24, PixelType_Gvsp_Mono8, value, 0, bytes([value]) * (31 * 24))
                pane.snap.click()
                self.until(lambda: pane.future is None)
                self.assertFalse(pane.view.pixmap().isNull())
                self.assertIn("正在保存", pane.status.text())
            self.assertFalse(pane.snap.isEnabled())
            self.assertTrue(pane.live.isEnabled())
            self.assertNotIn("已保存", self.dialog.log.toPlainText())
            self.dialog.close()
            self.until(lambda: pane.future is None)
            self.assertFalse(self.dialog.closed)
            self.io.set_camera_light.assert_called_with(1, False)
            self.device.apply_settings.assert_called_with(self.device.settings)
            unblock.set()
            self.until(lambda: self.dialog.closed)

        saved = sorted(pane.capture_dir.glob("cam2_debug_cam_*.png"))
        self.assertEqual(len(saved), MAX_PENDING_SAVES)
        self.assertEqual(self.owner.tool_page.train_files, list(map(str, saved)))
        for value, path in enumerate(saved):
            image = QtGui.QImage(str(path))
            self.assertEqual(image.pixelColor(30, 23).red(), value)
            self.assertIn(str(path), self.dialog.log.toPlainText())

    def test_late_save_failure_is_logged_without_changing_new_channel(self):
        pane = self.open_dialog()
        unblock = threading.Event()
        self.addCleanup(unblock.set)

        def fail_write(image, path):
            unblock.wait(3)
            raise OSError("disk full")

        with patch("ui.debug.tool_page.debug_camera_runtime._save_png", side_effect=fail_write):
            pane.snap.click()
            self.until(lambda: pane.future is None)
            self.dialog.points.selectRow(1)
            self.until(lambda: pane.future is None)
            new_status = pane.status.text()
            unblock.set()
            self.until(lambda: not pane.saves)
        self.assertEqual(pane.status.text(), new_status)
        self.assertTrue(pane.view.pixmap().isNull())
        self.assertTrue(pane.snap.isEnabled())
        self.assertIn("cam1_debug_cam_", self.dialog.log.toPlainText())
        self.assertIn("disk full", self.dialog.log.toPlainText())
        self.assertEqual(self.owner.tool_page.train_files, [])

    def test_live_preview_does_not_save_even_when_stopped_mid_frame(self):
        pane = self.open_dialog()
        pane.live.click()
        self.until(lambda: self.camera.capture_once.call_count >= 2)
        pane.live.click()
        self.until(lambda: pane.future is None)
        self.assertFalse((Path(self.owner.session.product_dir) / "debug_capture").exists())
        self.owner.tool_page._save_session.assert_not_called()

    def test_inflight_snapshot_keeps_original_channel_when_selection_changes(self):
        pane = self.open_dialog()
        folder = Path(self.owner.session.product_dir) / "debug_capture"
        blocked = threading.Event()
        self.addCleanup(blocked.set)
        def capture(*args, **kwargs):
            blocked.wait(3)
            return self.frame
        self.camera.capture_once.side_effect = capture
        pane.snap.click()
        self.until(lambda: self.camera.capture_once.called)
        self.dialog.points.selectRow(1)
        blocked.set()
        self.until(lambda: pane.future is None and not pane.saves)
        saved, = folder.iterdir()
        self.assertTrue(saved.name.startswith("cam1_debug_cam_"))
        self.assertEqual(pane.latest_training_paths, {"cam1": str(saved)})
        self.assertIn(str(saved), self.dialog.log.toPlainText())
        self.assertTrue(pane.view.pixmap().isNull())
        self.assertEqual(self.dialog.role(), "cam2")

    def test_failed_snapshot_does_not_save_stale_image(self):
        pane = self.open_dialog()
        folder = Path(self.owner.session.product_dir) / "debug_capture"
        pane.snap.click()
        self.until(lambda: pane.future is None and not pane.saves)
        saved, = folder.iterdir()
        self.camera.capture_once.side_effect = TimeoutError("camera timeout")
        pane.snap.click()
        self.until(lambda: pane.future is None)
        self.assertEqual(list(folder.iterdir()), [saved])
        self.assertIn("camera timeout", self.dialog.log.toPlainText())

    def test_save_error_keeps_preview_and_allows_retry(self):
        pane = self.open_dialog()
        folder = Path(self.owner.session.product_dir) / "debug_capture"
        folder.write_bytes(b"existing file")
        pane.snap.click()
        self.until(lambda: pane.future is None and not pane.saves)
        self.assertIn("保存失败", pane.status.text())
        self.assertIn(str(folder), self.dialog.log.toPlainText())
        self.assertFalse(pane.view.pixmap().isNull())
        self.assertEqual(folder.read_bytes(), b"existing file")
        folder.unlink()
        pane.snap.click()
        self.until(lambda: pane.future is None and not pane.saves)
        self.assertEqual(len(list(folder.glob("cam1_debug_cam_*.png"))), 1)

    def test_channel_change_discards_old_frame_and_turns_off_only_its_light(self):
        self.runtime.io_profile = "legacy"
        self.io.mapping = IoMapping.from_json_file(
            Path(__file__).resolve().parents[1] / "config/defaults/io_mapping.json")
        pane = self.open_dialog()
        self.dialog.points.selectRow(1)
        pane.light.click()
        self.until(lambda: pane.future is None)
        pane.live.click()
        self.dialog.points.selectRow(2)
        self.until(lambda: pane.future is None)
        self.assertEqual(self.io.set_camera_light.call_args_list, [call(2, True), call(2, False)])
        self.assertFalse(pane.live.isChecked())
        self.assertFalse(pane.snap.isEnabled())
        self.assertTrue(pane.view.pixmap().isNull())
        self.device.apply_settings.assert_called_with(self.device.settings)

    def test_slow_camera_does_not_block_axis_stop_or_resume_early(self):
        pane = self.open_dialog()
        blocked = threading.Event()
        def capture(*args, **kwargs):
            blocked.wait(3)
            return self.frame
        self.camera.capture_once.side_effect = capture
        self.addCleanup(blocked.set)
        pane.live.click()
        self.until(lambda: self.camera.capture_once.called)
        stopped = threading.Event()
        self.dialog.motion.stop = stopped.set
        self.dialog.stop_button.click()
        self.assertTrue(stopped.wait(.5))
        self.dialog.close()
        self.assertFalse(self.dialog.closed)
        blocked.set()
        self.until(lambda: self.dialog.closed)
        self.device.apply_settings.assert_called_with(self.device.settings)

    def test_capture_failure_and_failed_light_release_can_be_retried(self):
        pane = self.open_dialog()
        pane.light.click()
        self.until(lambda: pane.future is None)
        self.camera.capture_once.side_effect = TimeoutError("camera timeout")
        self.io.set_camera_light.side_effect = OSError("board failure")
        pane.live.click()
        self.until(lambda: bool(pane.release_error))
        self.assertFalse(pane.live.isChecked())
        self.assertIn("camera timeout", self.dialog.log.toPlainText())
        self.dialog.close()
        self.until(lambda: self.dialog.closing_result is None)
        self.assertFalse(self.dialog.closed)
        self.io.set_camera_light.side_effect = None
        pane.light.click()
        self.until(lambda: pane.future is None)
        self.assertFalse(pane.release_error)
        self.io.set_camera_light.assert_called_with(1, False)
        self.close_dialog()

    def test_no_camera_or_io_still_allows_offline_teaching(self):
        self.runtime._frame_grab_service = self.runtime._io_controller = None
        pane = self.open_dialog()
        self.assertFalse(pane.snap.isEnabled())
        self.assertFalse(pane.live.isEnabled())
        self.assertFalse(pane.light.isEnabled())
        self.assertTrue(self.dialog.connect_button.isEnabled())

    def test_connect_from_mapped_channel_and_keep_camera_and_panel_after_close(self):
        folder = Path(self.owner.session.product_dir)
        self.owner.session.camera_settings_path = folder / "camera_settings.json"
        with patch("infrastructure.audit_store.default_audit_db_path", return_value=folder / "audit.db"), \
                patch("services.machine_io.load_profile", return_value="axis"):
            ctrl = RuntimeController(self.owner.session, Mock(), SimpleNamespace(inspection_items=[]))
        self.addCleanup(ctrl.shutdown_trigger_worker)
        self.addCleanup(ctrl.shutdown_persistence)
        ctrl._camera_settings_store = self.runtime._camera_settings_store
        ctrl._manual_motion_active = True
        ctrl._io_controller = self.io
        ctrl._axis_panel = ctrl._di_poller = panel = AxisPanel(ctrl, self.io)
        panel.armed = True
        self.owner.runtime_ctrl = ctrl
        self.owner.tool_page.connected_debug_camera_serial.return_value = "SN1"
        self.device.capture_one_frame.return_value = self.frame
        bindings = []
        ctrl.physicalCameraBindingsChanged.connect(bindings.append)
        pane = self.open_dialog()
        self.dialog.points.selectRow(1)
        pane.light.click()
        self.until(lambda: pane.future is None)
        self.assertEqual(pane.serial.text(), "SN1")
        self.assertFalse(pane.snap.isEnabled())
        with patch("application.runtime.manual_preview.HikCameraManager") as manager, \
                patch.object(ctrl, "disconnect") as disconnect, patch.object(panel, "stop") as stop:
            manager.return_value.open_camera.return_value = self.device
            pane.connect_button.click()
            self.until(lambda: pane.future is None)
            self.assertTrue(pane.snap.isEnabled(), self.dialog.log.toPlainText())
            self.assertTrue(pane.live.isEnabled())
            self.assertEqual(bindings[-1], {"cam1": "SN1"})
            self.owner._require_permission.assert_called_with("runtime.connect_camera", "连接相机")
            self.owner.tool_page.release_debug_camera_for_runtime.assert_called_once()
            manager.return_value.open_camera.assert_called_once_with("SN1", settings=self.device.settings)
            self.assertIs(ctrl._runner.frame_grab_service, pane.session.camera)
            self.assertIs(ctrl._di_poller, panel)
            self.assertTrue(panel.armed)
            self.assertTrue(ctrl._manual_motion_active)
            pane.snap.click()
            self.until(lambda: pane.future is None)
            self.device.capture_one_frame.assert_called_once_with(timeout_ms=1000)
            self.assertEqual(self.device.apply_settings.call_args.args[0].gain, 4)
            self.close_dialog()
            self.assertEqual(ctrl.connected_physical_bindings(), {"cam1": "SN1"})
            self.device.apply_settings.assert_called_with(self.device.settings)
            self.assertEqual(self.io.set_camera_light.call_args_list, [call(1, True), call(1, False)])
            self.io.close.assert_not_called()
            self.device.close.assert_not_called()
            disconnect.assert_not_called()
            stop.assert_not_called()
        ctrl._tower_light_controller.close()

    def test_connection_denial_missing_serial_and_failed_open_allow_retry(self):
        self.runtime._frame_grab_service = None
        self.runtime._rebuild_runner = Mock()
        self.owner.runtime_page.camera_serial.return_value = ""
        pane = self.open_dialog()
        with patch("application.runtime.manual_preview.HikCameraManager") as manager:
            pane.connect_button.click()
            self.assertIn("序列号", pane.status.text())
            self.owner._require_permission.return_value = False
            pane.serial.setText(" SN1 ")
            pane.connect_button.click()
            manager.assert_not_called()
            self.owner._require_permission.return_value = True
            manager.return_value.open_camera.side_effect = OSError("camera busy")
            pane.connect_button.click()
            self.until(lambda: pane.future is None)
            manager.return_value.close.assert_called_once()
            self.runtime._rebuild_runner.assert_not_called()
            self.assertIn("camera busy", self.dialog.log.toPlainText())
            self.assertFalse(pane.snap.isEnabled())
            self.assertTrue(pane.connect_button.isEnabled())
            self.assertEqual(pane.serial.text(), "SN1")
            self.owner.runtime_page.set_camera_serial.assert_not_called()

            def attach(*, frame_grab_service):
                self.runtime._frame_grab_service = frame_grab_service
                return True
            self.runtime._rebuild_runner.side_effect = attach
            manager.return_value.open_camera.side_effect = None
            manager.return_value.open_camera.return_value = self.device
            pane.connect_button.click()
            self.until(lambda: pane.future is None)
            self.assertTrue(pane.snap.isEnabled())
            self.owner.runtime_page.set_camera_serial.assert_called_once_with("cam1", "SN1")
            self.runtime.disconnect.assert_not_called()

    def test_reconnect_after_lost_device_replaces_only_its_handle_and_restores_settings(self):
        manager = Mock()
        other = Mock(serial_number="SN2")
        manager.open_bound_cameras.return_value = {"cam1": self.device, "cam2": other}
        camera = self.runtime._frame_grab_service = FrameGrabService(manager)
        camera.open_bound_cameras({"cam1": "SN1", "cam2": "SN2"})
        pane = self.open_dialog()
        self.device.capture_one_frame.side_effect = TimeoutError("lost")
        self.device.apply_settings.side_effect = [None, OSError("offline")]
        pane.live.click()
        self.until(lambda: bool(pane.release_error))
        self.assertTrue(pane.connect_button.isEnabled())
        replacement = Mock(serial_number="SN1", settings=self.device.settings)
        replacement.capture_one_frame.return_value = self.frame
        manager.open_camera.return_value = replacement
        pane.connect_button.click()
        self.until(lambda: pane.future is None)
        self.assertFalse(pane.release_error)
        self.assertIsNone(pane.session.restore)
        manager.close_camera.assert_called_once_with(self.device)
        self.assertIs(camera.get_device("cam2"), other)
        pane.snap.click()
        self.until(lambda: pane.future is None)
        self.close_dialog()
        replacement.capture_one_frame.assert_called_once()
        replacement.apply_settings.assert_called_with(replacement.settings)
        other.close.assert_not_called()
        self.runtime.disconnect.assert_not_called()

    def test_duplicate_serial_and_reopen_failure_leave_other_camera_running(self):
        self.runtime._camera_settings_store.load_capture_config.return_value = {}
        manager = Mock()
        manager.open_bound_cameras.return_value = {"cam1": self.device}
        camera = self.runtime._frame_grab_service = FrameGrabService(manager)
        camera.open_bound_cameras({"cam1": "SN1"})
        pane = self.open_dialog()
        self.dialog.points.selectRow(1)
        pane.connect_button.click()
        self.assertIn("已绑定", pane.status.text())
        manager.open_camera.assert_not_called()
        manager.close_camera.assert_not_called()
        second = Mock(serial_number="SN2", settings=self.device.settings)
        manager.open_camera.side_effect = [second, OSError("offline"), second]
        pane.serial.setText("SN2")
        pane.connect_button.click()
        self.until(lambda: pane.future is None)
        self.assertTrue(pane.snap.isEnabled())
        pane.connect_button.click()
        self.until(lambda: pane.future is None)
        self.assertFalse(pane.snap.isEnabled())
        self.assertTrue(pane.connect_button.isEnabled())
        self.assertEqual(camera.roles(), ["cam1"])
        self.assertIs(camera.get_device("cam1"), self.device)
        pane.connect_button.click()
        self.until(lambda: pane.future is None)
        self.assertIs(camera.get_device("cam2"), second)
        manager.close_camera.assert_called_once_with(second)
        manager.close.assert_not_called()
        self.device.close.assert_not_called()

    def test_last_camera_reopen_failure_releases_sdk_and_allows_retry(self):
        manager = Mock()
        manager.open_bound_cameras.return_value = {"cam1": self.device}
        camera = self.runtime._frame_grab_service = FrameGrabService(manager)
        camera.open_bound_cameras({"cam1": "SN1"})
        manager.open_camera.side_effect = [OSError("unplugged"), self.device]
        pane = self.open_dialog()
        pane.connect_button.click()
        self.until(lambda: pane.future is None)
        manager.close.assert_called_once()
        self.assertFalse(pane.live.isEnabled())
        self.assertTrue(pane.connect_button.isEnabled())
        pane.connect_button.click()
        self.until(lambda: pane.future is None)
        self.assertTrue(pane.live.isEnabled())
        self.assertEqual(manager.enumerate_cameras.call_count, 2)
        self.runtime.disconnect.assert_not_called()

    def test_slow_connect_allows_axis_stop_and_channel_switch_and_delays_close(self):
        manager = Mock()
        self.runtime._frame_grab_service = FrameGrabService(manager)
        blocked = threading.Event()
        self.addCleanup(blocked.set)
        def connect(*args, **kwargs):
            blocked.wait(3)
            return self.device
        manager.open_camera.side_effect = connect
        pane = self.open_dialog()
        pane.connect_button.click()
        self.until(lambda: manager.open_camera.called)
        self.assertFalse(pane.connect_button.isEnabled())
        self.assertFalse(pane.light.isEnabled())
        stopped = threading.Event()
        self.dialog.motion.stop = stopped.set
        self.dialog.stop_button.click()
        self.assertTrue(stopped.wait(.5))
        self.dialog.points.selectRow(2)
        self.assertFalse(pane.connect_button.isEnabled())
        self.dialog.close()
        self.assertFalse(self.dialog.closed)
        blocked.set()
        self.until(lambda: self.dialog.closed)
        self.assertEqual(self.dialog.role(), "cam3")
        self.assertIn("未启用", pane.route.text())
        self.assertFalse(pane.snap.isEnabled())
        self.device.capture_one_frame.assert_not_called()

    def test_independent_camera_without_io_keeps_existing_settings(self):
        self.runtime._camera_settings_store.load_capture_config.return_value = {}
        self.runtime._io_controller = None
        self.camera.roles.return_value = ["cam2"]
        pane = self.open_dialog()
        self.assertEqual(self.dialog.role(), "cam2")
        self.assertFalse(pane.light.isEnabled())
        pane.snap.click()
        self.until(lambda: pane.future is None)
        self.camera.capture_once.assert_called_once_with("cam2", timeout_ms=1000)
        self.device.apply_settings.assert_not_called()
        self.io.set_camera_light.assert_not_called()

    def test_stopping_during_light_delay_or_leaving_page_cancels_capture(self):
        config = self.runtime._camera_settings_store.load_capture_config.return_value
        config["capture_channels"][0]["stable_delay_ms"] = 10000
        pane = self.open_dialog()
        pane.light.click()
        self.until(lambda: pane.future is None)
        pane.live.click()
        self.assertEqual(pane.pending, "grab")
        pane.live.click()
        self.assertIsNone(pane.pending)
        pane.snap.click()
        self.dialog.tabs.setCurrentIndex(1)
        self.until(lambda: pane.future is None)
        self.camera.capture_once.assert_not_called()
        self.io.set_camera_light.assert_called_with(1, False)

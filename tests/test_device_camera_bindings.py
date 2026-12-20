import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets

from application.product_session import ProductSession, SessionData
from common.camera_roles import CAMERA_ROLES
from infrastructure.camera_settings_store import CameraSettingsStore
from ui.debug.tool_page.camera_debug import _load_debug_role_binding, _save_debug_role_binding
from ui.debug.tool_page.debug_camera_flow import _refresh_debug_camera_list
from ui.shell.dialogs import prompt_connect_camera_bindings
from ui.shell.main_window import MainWindow
from ui.shell.runtime_bridge import startup_auto_connect_runtime_cameras


class DeviceCameraBindingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.device = root / "config" / "camera_settings.json"
        self.enterContext(patch("infrastructure.camera_settings_store.default_camera_settings_path",
                                return_value=self.device))
        self.serials = dict(zip(CAMERA_ROLES, ("SN1", "SN2", "SN3", "")))
        w = self.window = MainWindow.__new__(MainWindow)
        QtWidgets.QMainWindow.__init__(w)
        self.addCleanup(w.deleteLater)
        self.values = {}
        w.session = ProductSession(str(root / "products"))
        w.session.load()
        w.session.switch_product(w.session.current_product)
        w.runtime_ctrl = Mock()
        w.runtime_ctrl.connected_physical_roles.return_value = []
        w.runtime_ctrl.connected_roles.return_value = []
        w.runtime_ctrl._manual_motion_active = False
        w.runtime_page = Mock()
        w.runtime_page.camera_serial.side_effect = lambda role: self.values.get(role, "")
        w.runtime_page.set_camera_serial.side_effect = self.values.__setitem__
        w.runtime_page.camera_bindings.side_effect = lambda: dict(self.values)
        w.tool_page = Mock(session=w.session, inspection_items=[])
        w.motion_bar = Mock()
        w._bottom_status_bar = Mock()
        w._audit_event = Mock()
        w._require_permission = Mock(return_value=True)

    def test_save_once_then_create_and_restart(self):
        w = self.window
        with patch("ui.shell.main_window.prompt_connect_camera_bindings", return_value=(self.serials, None)):
            w._show_connect_dialog()
        w.runtime_page.connectCamerasRequested.emit.assert_not_called()
        self.assertEqual(w.session.load_session().runtime_camera_roles, [])
        self.assertEqual(w.session.create_product("NewProduct"), "")
        w.session.switch_product("NewProduct")
        w.session.save_products()
        self.values.clear()
        w.session = ProductSession(w.session.session_dir)
        w.session.load()
        w.session.switch_product(w.session.current_product)
        self.assertEqual(w.session.current_product, "NewProduct")
        w._restore_runtime_camera_bindings_from_session()
        self.assertEqual(self.values, self.serials)
        self.assertEqual(w._configured_runtime_camera_roles(), ["cam1", "cam2", "cam3"])
        w._startup_runtime_auto_connect_done = False
        startup_auto_connect_runtime_cameras(w, import_error=None)
        w.runtime_ctrl.try_connect_cameras.assert_called_once_with({"cam1":"SN1", "cam2":"SN2", "cam3":"SN3"})

    def test_product_subset_and_mapping_do_not_overwrite_device(self):
        w = self.window
        CameraSettingsStore().save_device_bindings(self.serials)
        saved = self.device.read_bytes()
        with patch("ui.shell.main_window.prompt_connect_camera_bindings", return_value=(self.serials, ["cam2"])):
            w._show_connect_dialog()
        w.runtime_page.connectCamerasRequested.emit.assert_called_with({"cam2": "SN2"})
        self.assertEqual(w.session.load_session().runtime_camera_roles, ["cam2"])
        w.session.switch_product("Other")
        store = CameraSettingsStore(w.session.camera_settings_path)
        store.save_capture_config("flexible", [
            dict(role=role, physical_role="cam3", enabled=role in ("cam1", "cam2"),
                 light_output=f"DO_LIGHT_CAM{i}", exposure_time_us=i * 1000)
            for i, role in enumerate(CAMERA_ROLES, 1)])
        before = store.path.read_bytes()
        w.tool_page._camera_settings_store = store
        w._restore_runtime_camera_bindings_from_session()
        self.assertEqual(_load_debug_role_binding(w.tool_page, "cam2"), "SN3")
        _save_debug_role_binding(w.tool_page, "cam2", "TEMP")
        with patch("ui.shell.main_window.prompt_connect_camera_bindings",
                   return_value=(self.serials, ["cam3"])) as prompt:
            w._show_connect_dialog()
        self.assertEqual(prompt.call_args.kwargs["enabled_roles"], ["cam3"])
        w.runtime_page.connectCamerasRequested.emit.assert_called_with({"cam3": "SN3"})
        self.assertEqual(store.path.read_bytes(), before)
        self.assertEqual(self.device.read_bytes(), saved)
        w.session.switch_product("Default")
        w._restore_runtime_camera_bindings_from_session()
        self.assertEqual(w._runtime_physical_camera_bindings(), {"cam2":"SN2"})

    def test_cleared_slot_and_existing_settings_survive_old_product(self):
        w = self.window
        store = CameraSettingsStore()
        store.save_for_role("cam2", "OLD", {"gain": 6.0})
        store.save_device_bindings(self.serials)
        w.session.save_session(SessionData(runtime_camera_serials={"cam4":"OLD4", "cam2":"OLD2"}))
        old = CameraSettingsStore(w.session.camera_settings_path)
        old.save_for_role("cam4", "OLD4", {"gain": 7.0})
        w.tool_page._camera_settings_store = old
        w._restore_runtime_camera_bindings_from_session()
        self.assertEqual(self.values, self.serials)
        self.assertEqual(_load_debug_role_binding(w.tool_page, "cam4"), "")
        self.assertEqual(store.load_for_role("cam2")["gain"], 6.0)
        self.assertEqual(old.load_for_role("cam4")["gain"], 7.0)
        w._on_runtime_active_roles_changed(["cam2"])
        self.assertEqual(store.device_bindings(), self.serials)

    def test_duplicate_rejected_without_partial_save(self):
        store = CameraSettingsStore()
        store.save_device_bindings(self.serials)
        with self.assertRaisesRegex(ValueError, "重复"):
            store.save_device_bindings(dict(self.serials, cam4=" sn1 "))
        self.assertEqual(store.device_bindings(), self.serials)

    def test_scan_never_substitutes_another_camera_for_an_offline_or_unbound_slot(self):
        CameraSettingsStore().save_device_bindings(self.serials)
        page = self.window.tool_page
        page._camera_settings_store = CameraSettingsStore(self.window.session.camera_settings_path)
        page.cmb_debug_camera = QtWidgets.QComboBox(self.window)
        page._load_debug_role_binding.side_effect = lambda role: _load_debug_role_binding(page, role)
        page._debug_camera_manager.enumerate_cameras.return_value = [
            SimpleNamespace(serial_number=s, model_name="Test", transport_layer="USB")
            for s in ("SN2", "SN1")
        ]
        for role, expected in [("cam1", "SN1"), ("cam2", "SN2"), ("cam3", None), ("cam4", None)]:
            page._selected_debug_camera_role.return_value = role
            _refresh_debug_camera_list(page)
            self.assertEqual(page.cmb_debug_camera.currentData(), expected)

    def test_cancel_does_not_override_existing_table(self):
        CameraSettingsStore().save_device_bindings(self.serials)
        with patch("ui.shell.main_window.prompt_connect_camera_bindings", return_value=None):
            self.window._show_connect_dialog()
        self.assertEqual(CameraSettingsStore().device_bindings(), self.serials)
        self.window.runtime_page.connectCamerasRequested.emit.assert_not_called()

    def test_all_slots_visible_even_for_one_physical_camera(self):
        observed = []
        def interact():
            d = self.app.activeModalWidget()
            fields = d.findChildren(QtWidgets.QLineEdit)
            observed.extend((e.objectName(), e.isVisible(), e.isReadOnly()) for e in fields)
            next(c for c in d.findChildren(QtWidgets.QCheckBox) if c.text()=="编辑本机编号").click()
            fields[-1].setText("SN4")
            next(b for b in d.findChildren(QtWidgets.QPushButton) if b.text()=="仅保存本机编号").click()
        QtCore.QTimer.singleShot(0, interact)
        result = prompt_connect_camera_bindings(self.window, cam1_serial="SN1", cam2_serial="SN2",
                    cam3_serial="SN3", enabled_roles=["cam1"], physical_roles_only=True, device_configured=True)
        self.assertEqual(observed, [(r, True, True) for r in CAMERA_ROLES])
        self.assertEqual(result, (dict(self.serials, cam4="SN4"), None))

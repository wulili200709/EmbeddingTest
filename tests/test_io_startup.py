import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets

from application.runtime import hardware
from application.runtime.axis_panel import AxisPanel
from common.runtime_camera_logging import RuntimeCameraLogService
from ui.workflow_dialog import WorkflowDialog


class BoardStartupTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ini = self.root / "NP-61x0-16I16O" / "nkio_config.ini"
        self.ini.parent.mkdir()
        self.ini.touch()
        self.runtime = SimpleNamespace(
            io_profile="legacy", _import_error=None, logAppended=Mock(), ioStatusChanged=Mock(),
            _io_controller=None, _axis_panel=None, _find_nkio_config_path=lambda: self.ini)
        self.runtime._emit_io_status = lambda *args: hardware._emit_io_status(self.runtime, *args)
        self.runtime._try_create_io_controller = lambda **kw: hardware._try_create_io_controller(self.runtime, **kw)
        self.raw = self.enterContext(patch("devices.nkio_board.NkioRawLib")).return_value
        self.raw.dll_path = self.root / "NKIOLIBx64.dll"
        self.raw.library_init.return_value = 0
        self.raw.read_do_word.return_value = (0, 0xFFFF)
        self.log = RuntimeCameraLogService(self.root / "test.log")
        self.addCleanup(self.log.shutdown)
        self.enterContext(patch("application.runtime.io_startup.record_runtime_camera_message", self.log.record))

    def test_failed_then_ready_logged_without_detailed_mode(self):
        self.raw.library_init.side_effect = [3, 0]
        self.assertFalse(hardware._initialize_startup_io(self.runtime))
        detail = self.runtime._io_status_detail
        self.assertIn("NKIO_EIO（3）", detail)
        self.assertIn("板卡初始化", detail)
        self.assertIn("NKDIO_LibraryInit", detail)
        self.assertIn("Windows 系统日志", detail)
        self.raw.library_deinit.assert_not_called()
        self.raw.read_do_word.assert_not_called()
        self.assertTrue(hardware._initialize_startup_io(self.runtime, force=True))
        self.assertTrue(hardware._initialize_startup_io(self.runtime))
        self.assertEqual(self.raw.library_init.call_count, 2)
        self.raw.write_do_word.assert_not_called()
        self.log.shutdown()
        lines = self.log.path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 6)
        failed, ready = lines[2], lines[5]
        for line in (failed, ready):
            for part in ("[IO-init]", "elapsed_ms=", str(self.ini), str(self.raw.dll_path), "io_mapping.json"):
                self.assertIn(part, line)
        self.assertIn("status=failed", failed)
        self.assertIn("status=ready", ready)
        self.assertIn("手动重试", ready)
        self.assertNotEqual(failed.split("id=")[1].split()[0], ready.split("id=")[1].split()[0])

    def test_busy_or_in_use_keeps_the_sdk_code_and_does_not_reissue_commands(self):
        for code, name in ((1, "NKIO_EBUSY"), (2, "NKIO_EINUSED")):
            with self.subTest(code=code):
                self.raw.library_init.return_value = code
                self.assertFalse(hardware._initialize_startup_io(self.runtime))
                self.assertIn(name, self.runtime._io_status_detail)
                self.assertIn("厂商调试工具", self.runtime._io_status_detail)
        self.assertEqual(self.raw.library_init.call_count, 2)
        self.raw.library_deinit.assert_not_called()
        self.raw.write_do_word.assert_not_called()

    def test_first_read_failure_releases_initialized_session_before_retry(self):
        self.raw.read_do_word.side_effect = [(4, 0), (0, 0)]
        self.assertFalse(hardware._initialize_startup_io(self.runtime))
        self.assertIn("首次读取输出", self.runtime._io_status_detail)
        self.raw.library_deinit.assert_called_once()
        self.assertTrue(hardware._initialize_startup_io(self.runtime, force=True))
        self.assertTrue(self.runtime._io_controller.is_open)
        self.raw.write_do_word.assert_not_called()

    def test_missing_ini_bad_mapping_and_missing_dll_are_distinct(self):
        self.runtime._find_nkio_config_path = lambda: None
        self.assertFalse(hardware._initialize_startup_io(self.runtime))
        self.assertIn("板卡配置", self.runtime._io_status_detail)
        self.runtime._find_nkio_config_path = lambda: self.ini
        with patch.object(hardware, "io_path", return_value=self.root / "missing.json"):
            self.assertFalse(hardware._initialize_startup_io(self.runtime))
        self.assertIn("点位映射", self.runtime._io_status_detail)
        with patch("devices.nkio_board.NkioRawLib", side_effect=OSError("missing DLL")):
            self.assertFalse(hardware._initialize_startup_io(self.runtime))
        self.assertIn("加载 DLL", self.runtime._io_status_detail)
        self.raw.library_init.assert_not_called()

    def test_axis_output_failure_releases_session_and_does_not_retry(self):
        self.runtime.io_profile = "axis"
        self.raw.write_do_word.return_value = 3
        with patch.object(hardware, "validate_wiring"), patch.object(AxisPanel, "start") as start:
            self.assertFalse(hardware._initialize_startup_io(self.runtime))
        self.assertIn("双轴输出初始化", self.runtime._io_status_detail)
        self.raw.library_deinit.assert_called_once()
        self.raw.write_do_word.assert_called_once()
        start.assert_not_called()

    def test_explicit_close_replaces_ready_but_does_not_mask_an_init_failure(self):
        rt = self.runtime
        rt._tower_light_controller = rt._light_controller = None
        self.raw.library_init.side_effect = [3, 0]
        self.assertFalse(hardware._initialize_startup_io(rt))
        hardware._close_io_controller(rt)
        self.assertIn("NKIO_EIO", rt._io_status_detail)
        self.assertTrue(hardware._initialize_startup_io(rt))
        hardware._close_io_controller(rt)
        self.raw.library_deinit.assert_called_once()
        self.assertFalse(rt._io_ready)
        self.assertEqual(rt._io_status_detail, "IO closed")

    def test_partial_panel_start_shutdown(self):
        first, second = Mock(), Mock()
        second.start.side_effect = RuntimeError("cannot start")
        first.is_alive.return_value = True
        second.is_alive.return_value = False
        panel = SimpleNamespace(threads=[first, second], closed=Mock())
        with self.assertRaises(RuntimeError):
            AxisPanel.start(panel)
        panel.closed.set.assert_called_once()
        first.join.assert_called_once()
        second.join.assert_not_called()


class DiagnosisUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_six_workflow_buttons(self):
        dialog = WorkflowDialog()
        self.addCleanup(dialog.deleteLater)
        names = [b.text() for b in dialog.findChildren(QtWidgets.QPushButton)]
        for name in ("手工线检测", "双轴定位检测", "皮带线检测（离线）", "视觉与设备联动", "设备动作控制", "I/O 点位定义"):
            self.assertIn(name, names)

    def test_failure_link_clears_on_recovery(self):
        from ui.shell.main_window import MainWindow
        host = SimpleNamespace(lbl_status_io_dot=QtWidgets.QLabel(), lbl_status_io_text=QtWidgets.QLabel(),
                               tool_page=Mock())
        detail = "I/O 初始化失败 · 首次读取输出"
        MainWindow._on_runtime_io_status_changed(host, False, detail, None)
        self.assertIn('href="io-diagnosis"', host.lbl_status_io_text.text())
        self.assertEqual(host.lbl_status_io_text.toolTip(), detail)
        MainWindow._on_runtime_io_status_changed(host, True, "ready", Mock())
        self.assertNotIn("io-diagnosis", host.lbl_status_io_text.text())
        from ui.i18n import tr
        MainWindow._on_runtime_io_status_changed(host, False, "IO closed", None)
        self.assertEqual(host.lbl_status_io_text.text(), tr("status.io_closed"))
        self.assertEqual(host.lbl_status_io_text.toolTip(), tr("status.io_closed"))
        MainWindow._on_runtime_io_status_changed(host, False, "I/O 关闭失败 · SDK", None)
        self.assertEqual(host.lbl_status_io_text.text(), tr("status.io_close_failed"))

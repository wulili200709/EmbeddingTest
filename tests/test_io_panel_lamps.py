"""Exercise the real debug dialog and panel poller with an in-memory board."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from application.runtime.axis_panel import AxisPanel
from devices.io_controller import IoController
from devices.io_mapping import IoMapping
from services.machine_io import inputs
from ui.debug.tool_page import ToolPage
from ui.debug.tool_page.io_debug_view import build_io_debug_page


class MemoryBoard:
    def __init__(self):
        self.di = 0x006A
        self.do = 0xFFFF
        self.is_open = True
        self.writes = []

    def read_di_word(self):
        return self.di

    def read_do_word(self):
        return self.do

    def set_do_channels(self, levels):
        self.writes.append(levels.copy())
        for port, high in levels.items():
            self.do = self.do | (1 << port) if high else self.do & ~(1 << port)


class LampToolPage(QtWidgets.QWidget):
    # Use the same dialog and handlers without starting cameras or loading a product.
    runtime_controller = ToolPage.runtime_controller
    open_io_debug_dialog = ToolPage.open_io_debug_dialog
    set_runtime_io_state = ToolPage.set_runtime_io_state
    _tool_dialog_title = ToolPage._tool_dialog_title
    _show_tool_dialog = ToolPage._show_tool_dialog
    _apply_runtime_io_debug_state = ToolPage._apply_runtime_io_debug_state
    _open_debug_io = ToolPage._open_debug_io
    _close_debug_io = ToolPage._close_debug_io
    _reset_debug_io_panels = ToolPage._reset_debug_io_panels
    _refresh_debug_io_snapshot = ToolPage._refresh_debug_io_snapshot
    _set_debug_output_channel = ToolPage._set_debug_output_channel

    def __init__(self, parent, path):
        super().__init__(parent)
        self.lite_mode = False
        self._default_io_mapping_path = lambda: path
        self._debug_io_controller = None
        self._debug_io_uses_runtime_controller = False
        self._debug_lamp_panel = None
        self._tool_dialogs = {}
        self._debug_io_timer = QtCore.QTimer(self)
        self._debug_io_timer.setInterval(500)
        self._debug_io_timer.timeout.connect(self._refresh_debug_io_snapshot)
        for key in ("di_cards", "di_hints", "di_indicators", "do_cards", "do_hints",
                    "do_channel_buttons", "output_buttons"):
            setattr(self, "_debug_" + key, {})
        build_io_debug_page(self, styles=dict(dark_bg="#222", panel_bg="#333", text_light="#eee",
                            text_dim="#ccc", compact_btn=""), standard_icon=lambda _: QtGui.QIcon(),
                            standard_pixmap=QtWidgets.QStyle.StandardPixmap)


class PanelLampDebugTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.main = QtWidgets.QWidget()
        self.main._has_permission = Mock(return_value=True)
        self.runtime = self.main.runtime_ctrl = SimpleNamespace(
            io_profile="axis", _axis_stop_requested=threading.Event(), _panelStart=Mock(),
            logAppended=Mock(), ngBoxSignalChanged=Mock(), _ngBoxEvent=Mock())
        path = Path(__file__).resolve().parents[1] / "config/defaults/io_mapping_axis.json"
        self.io = IoController(MemoryBoard(), IoMapping.from_json_file(path))
        self.board = self.io.board
        self.panel = self.runtime._axis_panel = AxisPanel(self.runtime, self.io)
        self.panel.poll(inputs(self.io), 0)
        self.board.writes.clear()
        self.page = LampToolPage(self.main, path)
        self.page.set_runtime_io_state(True, "ready", self.io)
        self.page.open_io_debug_dialog()
        self.dialog = self.page._tool_dialogs["io_debug"]
        self.buttons = self.page._debug_do_channel_buttons
        self.app.processEvents()
        self.addCleanup(self.main.deleteLater)
        self.addCleanup(self.page._debug_io_timer.stop)
        self.addCleanup(self.dialog.close)

    def click(self, port):
        self.assertTrue(self.buttons[port].isEnabled())
        QtTest.QTest.mouseClick(self.buttons[port], QtCore.Qt.MouseButton.LeftButton)

    def assert_lamps(self, green, blue, red):
        self.assertEqual([not bool(self.board.do & (1 << port)) for port in (5, 7, 9)],
                         [green, blue, red])
        for write in self.board.writes:
            self.assertEqual(set(write), {5, 7, 9})
            self.assertTrue(write[5] or write[9])

    def test_panel_lamps_use_standard_checked_output_color(self):
        self.board.do &= ~(1 << 2)
        self.page._refresh_debug_io_snapshot()
        self.click(7)
        for enabled in (True, False):
            colors = {}
            for port in (2, 7, 9):
                button = self.buttons[port]
                self.assertTrue(button.isChecked())
                button.setEnabled(enabled)
                image = button.grab().toImage()
                colors[port] = image.pixelColor(image.width() // 2, image.height() // 5).name()
            self.assertEqual(colors[7], colors[2])
            self.assertEqual(colors[9], colors[2])

    def test_clicks_survive_polling_and_restore_without_closing(self):
        self.assertEqual(self.board.writes, [])
        self.assertFalse(self.buttons[10].isEnabled())
        self.assert_lamps(False, False, True)
        self.click(5)
        self.assertEqual(len(self.board.writes), 1)
        self.assert_lamps(True, False, False)
        self.assertFalse(self.buttons[9].isChecked())
        self.click(7)
        for i in range(30):
            self.panel.poll(inputs(self.io), .02 * i)
        self.page._refresh_debug_io_snapshot()
        self.assertEqual(len(self.board.writes), 2)
        self.assert_lamps(True, True, False)
        self.click(9)
        self.assert_lamps(False, True, True)
        self.click(9)
        self.assert_lamps(False, True, False)
        self.click(7)
        self.assert_lamps(False, False, False)
        self.assertTrue(self.page.btn_debug_lamp_auto.isVisible())
        self.page.btn_debug_lamp_auto.click()
        self.assertTrue(self.dialog.isVisible())
        self.assertFalse(self.page.btn_debug_lamp_auto.isVisible())
        self.assert_lamps(False, False, True)
        self.runtime._panelStart.emit.assert_not_called()

    def test_all_dialog_exits_return_lamps_to_auto_and_leave_runtime_connected(self):
        for close in (self.dialog.close, self.dialog.hide, self.page.btn_debug_close_io.click,
                      lambda: QtTest.QTest.keyClick(self.dialog, QtCore.Qt.Key.Key_Escape)):
            self.page.open_io_debug_dialog()
            self.click(5)
            self.click(7)
            close()
            self.app.processEvents()
            self.assertFalse(self.dialog.isVisible())
            self.assert_lamps(False, False, True)
            self.assertTrue(self.io.is_open)
            self.page._set_debug_output_channel(5, True)
            self.assert_lamps(False, False, True)

    def test_safety_and_start_take_priority_without_stale_manual_outputs(self):
        self.click(5)
        self.board.di &= ~(1 << 5)
        self.panel.poll(inputs(self.io), 1)
        self.assert_lamps(False, True, True)
        self.page._refresh_debug_io_snapshot()
        self.assertFalse(self.buttons[7].isEnabled())
        self.board.di |= 1 << 5
        self.panel.poll(inputs(self.io), 2)
        self.assert_lamps(False, False, True)
        self.page._refresh_debug_io_snapshot()
        self.click(7)
        self.board.di &= ~(1 << 6)
        self.panel.poll(inputs(self.io), 3)
        self.assert_lamps(False, False, True)
        self.board.di |= 1 << 6
        self.panel.armed = True
        self.panel.poll(inputs(self.io), 4)
        self.page._refresh_debug_io_snapshot()
        self.click(7)
        self.board.di |= 1 << 2
        self.panel.poll(inputs(self.io), 5)
        self.assert_lamps(False, False, True)
        self.runtime._panelStart.emit.assert_called_once()
        self.assertFalse(self.panel.test_lamp("reset_led", True))
        self.panel.pending = None
        self.panel.running = self.panel.active = True
        self.panel.poll(inputs(self.io), 6)
        self.page._refresh_debug_io_snapshot()
        self.assertTrue(all(not self.buttons[i].isEnabled() for i in (5, 7, 9)))
        self.assert_lamps(True, False, False)
        self.dialog.close()
        self.assert_lamps(True, False, False)

    def test_permission_loss_read_failure_and_disconnect_release_control(self):
        self.click(5)
        self.main._has_permission.return_value = False
        self.page._apply_runtime_io_debug_state()
        self.assert_lamps(False, False, True)
        self.assertFalse(self.buttons[5].isEnabled())
        self.main._has_permission.return_value = True
        self.page._apply_runtime_io_debug_state()
        self.click(5)
        with patch.object(self.board, "read_di_word", side_effect=OSError("offline")):
            self.page._refresh_debug_io_snapshot()
        self.assert_lamps(False, False, True)
        self.assertFalse(self.buttons[5].isEnabled())
        self.page._refresh_debug_io_snapshot()
        self.click(7)
        self.page.set_runtime_io_state(False, "disconnected")
        self.assert_lamps(False, False, True)

    def test_motion_setup_and_controller_replacement_end_lamp_test(self):
        self.click(5)
        self.runtime._manual_motion_active = True
        self.panel.poll(inputs(self.io), 1)
        self.page._refresh_debug_io_snapshot()
        self.assert_lamps(False, False, True)
        self.assertFalse(self.buttons[5].isEnabled())
        self.runtime._manual_motion_active = False
        self.panel.poll(inputs(self.io), 2)
        self.page._refresh_debug_io_snapshot()
        self.assert_lamps(False, False, True)
        self.click(7)
        replacement = IoController(MemoryBoard(), self.io.mapping)
        self.runtime._axis_panel = AxisPanel(self.runtime, replacement)
        self.page.set_runtime_io_state(True, "replaced", replacement)
        self.assert_lamps(False, False, True)
        self.assertEqual(replacement.board.writes, [])
        self.assertFalse(self.buttons[7].isEnabled())

    def test_failed_click_clears_manual_state_and_preserves_readback(self):
        with patch.object(self.board, "set_do_channels", side_effect=OSError("temporary fault")), \
                patch.object(QtWidgets.QMessageBox, "critical") as error:
            self.click(5)
            error.assert_called_once()
        self.assertFalse(self.buttons[5].isChecked())
        self.assertTrue(self.buttons[9].isChecked())
        self.assertEqual(self.panel.lamp_test_status(), "auto")
        self.panel.poll(inputs(self.io), 1)
        self.assert_lamps(False, False, True)

    def test_failed_restore_retried_by_panel_and_test_never_resumes(self):
        self.runtime.logAppended.emit.assert_called_once()
        self.assertIn("输入采样", self.runtime.logAppended.emit.call_args.args[0])
        self.runtime.logAppended.emit.reset_mock()
        self.click(5)
        with patch.object(self.board, "set_do_channels", side_effect=OSError("temporary fault")):
            self.dialog.close()
        self.runtime.logAppended.emit.assert_called_once()
        self.assertIn("恢复按钮盒自动灯控失败", self.runtime.logAppended.emit.call_args.args[0])
        self.panel.poll(inputs(self.io), 1)
        self.assert_lamps(False, False, True)
        self.assertEqual(self.panel.lamp_test_status(), "auto")

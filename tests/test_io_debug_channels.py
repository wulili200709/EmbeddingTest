import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6 import QtGui, QtWidgets

from devices.io_mapping import IoMapping
from ui.debug.tool_page import debug_io_flow as flow
from ui.debug.tool_page.io_debug_view import build_io_debug_page
from ui.debug.tool_page.io_labels import IoLabelDialog
from ui.i18n import LANG_EN, LANG_ZH, language_code, set_language


class DebugChannelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.old_lang = language_code()
        set_language(LANG_ZH, persist=False)
        self.addCleanup(set_language, self.old_lang, persist=False)
        self.path = Path(__file__).resolve().parents[1] / "config/defaults/io_mapping_axis.json"
        mapping = IoMapping.from_json_file(self.path)
        self.o = o = SimpleNamespace(
            _debug_io_controller=Mock(is_open=True, mapping=mapping),
            _default_io_mapping_path=lambda: self.path, _open_debug_io=Mock(), _close_debug_io=Mock(),
            _refresh_debug_io_snapshot=Mock(), _set_debug_output_channel=Mock(),
            **{f"_debug_{k}": {} for k in ("di_cards", "di_hints", "di_indicators", "do_cards",
                                          "do_hints", "do_channel_buttons", "output_buttons")})
        build_io_debug_page(o, styles=dict(dark_bg="#222", panel_bg="#333", text_light="#fff",
                            text_dim="#ccc", compact_btn=""), standard_icon=lambda _: QtGui.QIcon(),
                            standard_pixmap=QtWidgets.QStyle.StandardPixmap)
        o.io_debug_page.resize(1080, 560)
        o.io_debug_page.show()
        self.app.processEvents()
        self.addCleanup(o.io_debug_page.close)

    def test_all_ports_visible_offline_and_fit_default_window(self):
        o = self.o
        flow._reset_debug_io_panels(o)
        for group in (o._debug_di_cards, o._debug_do_cards):
            self.assertEqual(list(group), list(range(16)))
            self.assertTrue(all(widget.isVisible() for widget in group.values()))
        self.assertTrue(all(not b.isEnabled() for b in o._debug_do_channel_buttons.values()))
        self.assertIn("脚踏", o._debug_di_hints[0].text())
        self.assertIn("—", o._debug_di_hints[15].text())
        self.app.processEvents()
        scroll = o.io_debug_page.findChild(QtWidgets.QScrollArea)
        self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
        self.assertEqual(scroll.verticalScrollBar().maximum(), 0)

    def test_or_box_inputs_display_each_physical_level(self):
        mapping = IoMapping.from_dict({"di": {"ng_box": {"channel": [7, 8, 9], "logic": "OR"}}})
        flow._render_channels(self.o, mapping, 1 << 8, 0)
        for ch in (7, 8, 9):
            hint = self.o._debug_di_hints[ch]
            self.assertIn("ng_box", hint.toolTip())
            self.assertIn("HIGH" if ch == 8 else "LOW", hint.text())

    def test_live_raw_polarity_labels_and_read_only(self):
        o = self.o
        flow._update_debug_io_panels(o, 0x8002, 0x8020)
        self.assertIn("HIGH", o._debug_di_hints[15].text())
        self.assertIn("NG BOX", o._debug_di_hints[1].text())
        self.assertIn("ng_box", o._debug_di_hints[1].toolTip())
        self.assertNotIn("#2fbf71", o._debug_di_indicators[3].styleSheet())
        self.assertIn("HIGH", o._debug_do_hints[15].text())
        self.assertFalse(o._debug_do_channel_buttons[15].isEnabled())
        # DO5 is owned by the panel and active-low. DO8 is the writable buzzer.
        self.assertFalse(o._debug_do_channel_buttons[5].isEnabled())
        self.assertFalse(o._debug_do_channel_buttons[5].isChecked())
        self.assertTrue(o._debug_do_channel_buttons[8].isChecked())
        self.assertTrue(o._debug_do_channel_buttons[8].isEnabled())
        self.assertIn("foot_switch", o._debug_di_hints[0].toolTip())
        o._set_debug_output_channel.assert_not_called()
        flow._update_debug_io_panels(o, (1 << 3) | (1 << 6), 0)
        self.assertIn("#2fbf71", o._debug_di_indicators[3].styleSheet())
        self.assertIn("#2fbf71", o._debug_di_indicators[6].styleSheet())
        set_language(LANG_EN, persist=False)
        flow._update_debug_io_panels(o, 0, 0)
        self.assertIn("Blue panel lamp", o._debug_do_hints[7].text())
        self.assertIn("LOW", o._debug_do_hints[15].text())

    def test_safety_ok_and_curtain_have_distinct_hints_and_blue_reports_di5(self):
        o = self.o
        flow._update_debug_io_panels(o, 0x006A, 0xFDFB)
        self.assertIn("Safety OK", o._debug_di_hints[5].text())
        self.assertIn("safety_ok", o._debug_di_hints[5].toolTip())
        self.assertIn("curtain_clear", o._debug_di_hints[6].toolTip())
        blue = o._debug_do_channel_buttons[7]
        self.assertIn("DI_5 Safety OK", blue.toolTip())
        self.assertFalse(blue.isChecked())
        self.assertFalse(blue.isEnabled())
        flow._update_debug_io_panels(o, 0x004A, 0xFD7B)
        self.assertTrue(blue.isChecked())
        o._set_debug_output_channel.assert_not_called()

    def test_red_lamp_follow_mode_reports_source_but_remains_read_only(self):
        data = json.loads(self.path.read_bytes())
        data["stop_led_source"] = "machine_off_raw"
        self.o._debug_io_controller.mapping = IoMapping.from_dict(data)
        flow._update_debug_io_panels(self.o, 0x006A, 0xFD7F)
        red = self.o._debug_do_channel_buttons[9]
        self.assertIn("运行时红灯灭", red.toolTip())
        self.assertIn("跟随 DI_3", red.toolTip())
        self.assertTrue(red.isChecked())
        self.assertFalse(red.isEnabled())
        self.assertIn("只读", red.toolTip())
        self.assertTrue(self.o._debug_do_channel_buttons[8].isEnabled())
        flow._update_debug_io_panels(self.o, 0x0062, 0xFF7F)
        self.assertFalse(red.isChecked())
        self.o._set_debug_output_channel.assert_not_called()

    def test_read_failure_clears_stale_states_and_recovers(self):
        o = self.o
        board = o._debug_io_controller.board
        board.read_di_word.return_value = 1 << 15
        board.read_do_word.return_value = 0
        flow._refresh_debug_io_snapshot(o)
        board.read_do_word.side_effect = OSError("offline")
        flow._refresh_debug_io_snapshot(o)
        self.assertIn("—", o._debug_di_hints[15].text())
        self.assertFalse(o._debug_do_channel_buttons[8].isEnabled())
        board.read_do_word.side_effect = None
        flow._refresh_debug_io_snapshot(o)
        self.assertTrue(o._debug_do_channel_buttons[8].isEnabled())
        o._debug_io_controller.mapping = IoMapping.from_json_file(self.path.with_name("io_mapping.json"))
        flow._refresh_debug_io_snapshot(o)
        self.assertIn("HIGH", o._debug_di_hints[15].text())
        self.assertIn("蜂鸣器", o._debug_do_hints[5].text())
        self.assertNotIn("蜂鸣器", o._debug_do_hints[8].text())

    def test_edit_axis_labels_refreshes_live_panel_without_writing_outputs(self):
        o = self.o
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / self.path.name
            initial = json.loads(self.path.read_text(encoding="utf-8"))
            initial["wiring_verified"] = True
            initial["nkio_config_path"] = "local.ini"
            path.write_text(json.dumps(initial), encoding="utf-8")
            o._default_io_mapping_path = lambda: path
            o._refresh_debug_io_snapshot = lambda: flow._update_debug_io_panels(o, 0, 0)
            def change(dialog):
                dialog.fields["DO5"].setText("面板运行灯")
                dialog.fields["DI3"].clear()
                dialog.fields["DO15"].setText("备用端子")
                dialog.accept()
                return dialog.result()
            with patch.object(IoLabelDialog, "exec", change):
                o.btn_debug_io_labels.click()
            saved = json.loads(path.read_text(encoding="utf-8"))
            initial["panel_labels"]["DO5"]["zh_CN"] = "面板运行灯"
            del initial["panel_labels"]["DI3"]["zh_CN"]
            initial["panel_labels"]["DO15"] = {"zh_CN": "备用端子"}
            self.assertEqual(saved, initial)
            self.assertIn("面板运行灯", o._debug_do_hints[5].text())
            self.assertIn("备用端子", o._debug_do_hints[15].text())
            self.assertIn("停止按钮", o._debug_di_hints[3].text())
            self.assertFalse(o._debug_do_channel_buttons[5].isEnabled())
            self.assertFalse(o._debug_do_channel_buttons[15].isEnabled())
            self.assertNotIn("#2fbf71", o._debug_di_indicators[3].styleSheet())
            self.assertIn("run_led", o._debug_do_hints[5].toolTip())
            o._set_debug_output_channel.assert_not_called()
            o._debug_io_controller.set_output.assert_not_called()
            set_language(LANG_EN, persist=False)
            o._refresh_debug_io_snapshot()
            self.assertIn("Green panel lamp", o._debug_do_hints[5].text())

    def test_offline_legacy_names_and_clear_preserve_polarity_and_wiring(self):
        o = self.o
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "io_mapping.json"
            data = json.loads(self.path.with_name(path.name).read_text(encoding="utf-8"))
            data["di"]["foot_switch"]["active_high"] = False
            path.write_text(json.dumps(data), encoding="utf-8")
            o._default_io_mapping_path = lambda: path
            o._debug_io_controller = None
            o._refresh_debug_io_snapshot = lambda: flow._refresh_debug_io_snapshot(o)
            def rename(dialog):
                dialog.fields["DI0"].setText("左脚踏")
                dialog.fields["DO3"].setText("上方光源")
                dialog.accept()
                return dialog.result()
            with patch.object(IoLabelDialog, "exec", rename):
                o.btn_debug_io_labels.click()
            self.assertIn("上方光源", o._debug_do_hints[3].text())
            flow._render_channels(o, IoMapping.from_json_file(path), 0, 0)
            self.assertIn("左脚踏", o._debug_di_hints[0].text())
            self.assertIn("#2fbf71", o._debug_di_indicators[0].styleSheet())
            dialog = IoLabelDialog(o.io_debug_page, path)
            dialog.fields["DO3"].clear()
            dialog.save_labels()
            flow._reset_debug_io_panels(o)
            self.assertIn("相机1光源", o._debug_do_hints[3].text())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")),
                             {**data, "panel_labels": {"DI0": {"zh_CN": "左脚踏"}}})

    def test_cancel_and_mapping_change_do_not_overwrite_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / self.path.name
            source = self.path.read_bytes()
            path.write_bytes(source)
            dialog = IoLabelDialog(self.o.io_debug_page, path)
            dialog.fields["DO3"].setText("改名")
            dialog.reject()
            self.assertEqual(path.read_bytes(), source)
            other = self.path.with_name("io_mapping.json").read_bytes()
            path.write_bytes(other)
            with self.assertRaises(ValueError):
                dialog.save_labels()
            self.assertEqual(path.read_bytes(), other)

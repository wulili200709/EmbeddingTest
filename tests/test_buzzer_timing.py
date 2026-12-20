"""Exercise the settings dialog and the real timers with an in-memory I/O board."""
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets as W

from application.runtime.controller import RuntimeController
from devices.tower_light_controller import TowerLightController
from services import inspection_workflow as wf
from ui.shell.dialogs import TowerLightSettingsStore, prompt_tower_light_settings


class BuzzerTimingTests(unittest.TestCase):
    def test_two_seconds_not_cut_by_half_second_red_and_one_second_idle(self):
        # The original callback for the blue lamp also cancelled this pulse.
        runs = []
        for delay, axis in ((1.0, False), (0.0, True)):
            io = Mock()
            stamps = []
            io.set_buzzer.side_effect = lambda state, events=stamps: events.append((state, time.monotonic()))
            controller = TowerLightController(io, ng_flash_ms=500, ng_buzzer_ms=2000, idle_blue_delay_s=delay)
            self.addCleanup(controller.close)
            wf.parse(wf.example(axis)).show_result(controller, False)
            runs.append((controller, stamps, controller._buzzer_timer))
        for controller, stamps, timer in runs:
            timer.join(timeout=4)
            self.assertEqual([state for state, _ in stamps], [True, False])
            self.assertGreaterEqual(stamps[1][1] - stamps[0][1], 1.95)
            self.assertEqual(controller.state, "waiting")

    def test_saving_does_not_sound_or_cancel_an_active_pulse(self):
        io = Mock(is_open=True)
        controller = TowerLightController(io, ng_buzzer_ms=500, ng_flash_ms=500)
        self.addCleanup(controller.close)
        rt = SimpleNamespace(_io_controller=io, _tower_light_controller=controller,
                             io_profile="axis", _update_status=Mock())
        controller.show_ng()
        timer = controller._buzzer_timer
        RuntimeController.update_tower_light_settings(rt, {"ng_buzzer_ms": 2000, "prefer_device_buzzer": 1})
        self.assertIs(controller._buzzer_timer, timer)
        self.assertNotIn("prefer_device_buzzer", rt._tower_light_settings)
        io.set_buzzer.assert_called_once_with(True)
        controller.enter_inspecting()
        self.assertFalse(io.set_buzzer.call_args.args[0])
        controller.show_ng()
        self.assertEqual(controller._buzzer_timer.interval, 2)
        controller.all_off()
        self.assertIsNone(controller._buzzer_timer)
        self.assertFalse(io.set_buzzer.call_args.args[0])

    def test_upgrade_drops_old_priority_once_and_preserves_local_values(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("ui.shell.dialogs.writable_embedding_test_root", return_value=root))
        store = TowerLightSettingsStore()
        old = dict(store.default_settings(), ng_buzzer_ms=2000, prefer_device_buzzer=1)
        store.path().write_text(json.dumps(old), encoding="utf-8")
        loaded = store.load()
        self.assertTrue(store.removed_buzzer_override)
        self.assertEqual(loaded["ng_buzzer_ms"], 2000)
        self.assertNotIn("prefer_device_buzzer", loaded)
        self.assertEqual(loaded, store.load())
        self.assertFalse(store.removed_buzzer_override)

    def test_new_examples_follow_device_and_zero_disables_buzzer(self):
        for source in (wf.example(False), wf.example(True), wf.io_example()):
            flow = wf.parse(source)
            self.assertIsNone(flow.buzzer_ms)
            controller = TowerLightController(Mock(), ng_buzzer_ms=0)
            self.addCleanup(controller.close)
            flow.show_result(controller, False)
            controller.io.set_buzzer.assert_not_called()
            self.assertIn("蜂鸣器  本机关闭", flow.preview(False, tower_settings={"ng_buzzer_ms": 0}))
            controller.close()


class TimingDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = W.QApplication.instance() or W.QApplication([])
        self.owner = W.QWidget()
        self.addCleanup(self.owner.deleteLater)
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.owner.session = SimpleNamespace(product_dir=self.path)
        self.owner._require_permission = Mock(return_value=True)
        self.owner._audit_event = Mock()
        self.settings = dict(ok_flash_ms=150, ng_flash_ms=900, ng_buzzer_ms=2000, idle_blue_delay_ms=1000)
        self.owner.runtime_ctrl = SimpleNamespace(
            _session=self.owner.session, io_profile="legacy", _lock_on_ng=True,
            _trigger_lock=threading.Lock(), _trigger_future=None, _busy=False,
            _manual_motion_active=False, _tower_light_settings=self.settings,
            _required_roles=lambda: ["cam1", "cam2", "cam3"])
        self.enterContext(patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes))

    def show_settings(self, edit):
        errors = []

        def interact():
            dialog = self.app.activeModalWidget()
            try:
                edit(dialog)
                dialog.accept()
            except Exception as exc:
                errors.append(exc)
                dialog.reject()

        QtCore.QTimer.singleShot(0, interact)
        result = prompt_tower_light_settings(self.owner, current_settings=self.settings)
        if errors:
            raise errors[0]
        return result

    def test_without_yaml_and_with_follow_device_all_fields_editable(self):
        for text in (None, wf.example(False).replace("500", "跟随设备")):
            if text:
                wf.save_product(self.path, text, None)

            def edit(dialog):
                self.assertFalse(any(s.isReadOnly() for s in dialog.findChildren(W.QSpinBox)))
                dialog.findChild(W.QSpinBox, "ngBuzzerDuration").setValue(0)
                self.assertFalse(dialog.findChild(W.QPushButton, "ngBuzzerDurationYaml").isVisible())

            self.assertEqual(self.show_settings(edit), dict(self.settings, ng_buzzer_ms=0))
            self.assertEqual(wf.active_source(self.path), text)

    def test_mixed_settings_never_copy_product_values_back_to_device(self):
        text = wf.example(True).replace("跟随设备", "300")
        wf.save_product(self.path, text, None)
        self.owner.runtime_ctrl.io_profile = "axis"

        def edit(dialog):
            for name, locked, value in [("okFlashDuration", True, 500), ("ngFlashDuration", False, 900),
                                        ("ngBuzzerDuration", True, 300), ("idleBlueDelay", True, 0)]:
                spin = dialog.findChild(W.QSpinBox, name)
                self.assertEqual((spin.isReadOnly(), spin.value()), (locked, value))
            dialog.findChild(W.QSpinBox, "ngFlashDuration").setValue(650)
            self.assertIsNone(dialog.findChild(W.QCheckBox, "preferDeviceBuzzer"))

        self.assertEqual(self.show_settings(edit), dict(self.settings, ng_flash_ms=650))
        self.assertEqual(wf.active_source(self.path), text)

    def test_jump_to_exact_value_enable_and_reload_without_touching_machine(self):
        text = "# 💡 蜂鸣器鸣响: 888\n" + wf.example(False).replace("红灯闪烁: 500", "红灯闪烁: 620")
        text = text.replace("蜂鸣器鸣响: 跟随设备", "{'蜂鸣器鸣响': 300} # 蜂鸣器鸣响: 999")
        wf.save_product(self.path, text.replace("\r\n", "\n").replace("\n", "\r\n"), None)
        selected = []

        def edit(dialog):
            for name in ("okFlashDuration", "ngFlashDuration", "ngBuzzerDuration"):
                def use_editor():
                    editor = self.app.activeModalWidget()
                    try:
                        cursor = editor.editor.textCursor()
                        selected.append((cursor.selectedText(), editor.branch.currentIndex()))
                        if name == "ngBuzzerDuration":
                            cursor.insertText("跟随设备")
                            editor.validate()
                            editor.apply_button.click()
                    finally:
                        editor.reject()

                QtCore.QTimer.singleShot(0, use_editor)
                dialog.findChild(W.QPushButton, name + "Yaml").click()
            spin = dialog.findChild(W.QSpinBox, "ngBuzzerDuration")
            self.assertFalse(spin.isReadOnly())
            self.assertEqual(spin.value(), 2000)

        self.assertEqual(self.show_settings(edit), self.settings)
        self.assertEqual(selected, [("500", 0), ("620", 1), ("300", 1)])
        self.assertIsNone(wf.parse(wf.active_source(self.path)).buzzer_ms)
        self.assertEqual(len(list((self.path / "workflow_history").glob("*.yaml"))), 1)
        self.assertFalse(self.owner.runtime_ctrl._manual_motion_active)

    def test_jump_respects_permissions_and_busy_runtime(self):
        wf.save_product(self.path, wf.example(False), None)

        def edit(dialog):
            link = dialog.findChild(W.QPushButton, "okFlashDurationYaml")
            self.owner._require_permission.return_value = False
            link.click()
            self.owner._require_permission.assert_called_once_with("io.debug", "检测流程（YAML）")
            self.owner._require_permission.return_value = True
            self.owner.runtime_ctrl._busy = True
            with patch.object(W.QMessageBox, "information") as info:
                link.click()
                self.assertIn("检测正在进行", info.call_args.args[-1])

        self.assertEqual(self.show_settings(edit), self.settings)
        self.assertEqual(wf.active_source(self.path), wf.example(False))

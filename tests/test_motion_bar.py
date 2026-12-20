import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from services.automatic_motion import MotionProgress
from ui.shell.motion_bar import MotionBar


class MotionBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        language = patch("ui.shell.motion_bar.language_code", return_value="zh")
        language.start()
        self.addCleanup(language.stop)
        self.window = QtWidgets.QWidget()
        self.addCleanup(self.window.deleteLater)
        self.levels = dict(safety_ok=True, curtain_clear=True)
        panel = SimpleNamespace(single_cycle=True, state=SimpleNamespace(previous=self.levels))
        self.window.runtime_ctrl = SimpleNamespace(_axis_panel=panel)
        self.window.main_pages = Mock()
        self.window.tool_page = Mock()
        self.bar = MotionBar(self.window)
        self.bar.state = MotionProgress("test", "servo", "idle")
        self.bar.points = {"cam1": (94071, 438661)}
        self.bar.roles = ["cam1"]

    def test_waiting_and_timeout_do_not_show_a_camera_target(self):
        for axis in (1, 2):
            self.bar.update_progress(MotionProgress("test", "servo", f"enabling_{axis}"))
            self.assertEqual(self.bar.status.text(), f"等待轴{axis}使能确认")
            self.assertNotIn("438661", self.bar.values.text())
        detail = "轴2使能确认超时，限时 500 ms，轴2 AL=00000000 SC=00068000"
        self.bar.update_progress(MotionProgress("test", "servo", "error", detail=detail))
        self.assertIn("轴2使能确认超时", self.bar.status.text())
        self.assertEqual(self.bar.status.toolTip(), detail)
        self.assertNotIn("438661", self.bar.values.text())

    def test_curtain_warning_does_not_replace_last_error_or_start_a_cycle(self):
        detail = "轴1 存在 STO 报警，轴1 AL=00020000 SC=00060004"
        self.bar.update_progress(MotionProgress("test", "servo", "error", detail=detail))
        self.levels["curtain_clear"] = False
        self.bar.render()
        self.assertEqual(self.bar.input_warning.text(), "光栅未就绪")
        self.assertFalse(self.bar.input_warning.isHidden())
        self.levels["curtain_clear"] = True
        self.bar.render()
        self.assertTrue(self.bar.input_warning.isHidden())
        self.assertIn("轴1 存在 STO 报警", self.bar.status.text())
        self.assertEqual(self.bar.state.stage, "error")

    def test_ready_then_move_shows_target_only_during_move(self):
        self.bar.update_progress(MotionProgress("test", "servo", "axes_ready"))
        self.assertEqual(self.bar.status.text(), "双轴准备完成")
        self.bar.update_progress(MotionProgress("test", "servo", "moving", "cam1",
                                               targets=self.bar.points["cam1"]))
        self.assertIn("438661", self.bar.values.text())

    def test_alarm_action_only_in_idle_servo_runtime(self):
        self.bar.render()
        self.assertFalse(self.bar.alarm_button.isHidden())
        with patch("ui.shell.motion_bar.open_axis_alarms") as show:
            self.bar.alarm_button.click()
            show.assert_called_once_with(self.window)
            self.bar.update_progress(MotionProgress("test", "servo", "waiting"))
            self.assertFalse(self.bar.alarm_button.isEnabled())
            self.bar.alarm_button.click()
            show.assert_called_once()
            self.bar.update_progress(MotionProgress("test", "servo", "error"))
            self.assertTrue(self.bar.alarm_button.isEnabled())
            self.window.main_pages.currentWidget.return_value = self.window.tool_page
            self.window.tool_page.current_camera_role.return_value = "cam1"
            self.bar.render()
            self.assertTrue(self.bar.alarm_button.isHidden())
            self.window.main_pages.currentWidget.return_value = None
            self.bar.state = MotionProgress("test", "simulation", "idle")
            self.bar.render()
            self.assertTrue(self.bar.alarm_button.isHidden())

    def test_recovery_button_only_for_stopped_real_axes_and_correct_park_target(self):
        self.bar.render()
        self.assertFalse(self.bar.recovery_button.isHidden())
        with patch("ui.shell.motion_bar.open_axis_recovery") as show:
            self.bar.update_progress(MotionProgress("test", "servo", "moving", "cam1"))
            self.bar.recovery_button.click()
            show.assert_not_called()
            self.bar.update_progress(MotionProgress("test", "servo", "error"))
            self.bar.recovery_button.click()
            show.assert_called_once_with(self.window)
        self.bar.update_progress(MotionProgress("test", "servo", "recovered", "park", (30, 15), (30, 15)))
        self.assertTrue(self.bar.recovery_button.isEnabled())
        self.assertIn("已回避让点", self.bar.status.text())
        self.assertIn("30 / 30", self.bar.values.text())
        self.window.main_pages.currentWidget.return_value = self.window.tool_page
        self.window.tool_page.current_camera_role.return_value = "cam1"
        self.bar.render()
        self.assertTrue(self.bar.recovery_button.isHidden())
        self.assertNotIn("已回避让点", self.bar.status.text())
        self.window.main_pages.currentWidget.return_value = None
        self.bar.state = MotionProgress("test", "simulation", "idle")
        self.bar.render()
        self.assertTrue(self.bar.recovery_button.isHidden())

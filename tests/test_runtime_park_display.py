import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets as W

from services.automatic_motion import MotionProgress
from ui.i18n import tr
from ui.shell.layout import build_main_window_ui
from ui.shell.main_window import MainWindow


class RuntimeParkDisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.win = win = W.QMainWindow()
        self.addCleanup(win.deleteLater)
        self.addCleanup(win.close)
        win.session = win.algo = None
        win._update_brand_banner_pixmap = Mock()
        win._runtime_mode_settings = {}
        win._release_password = ""
        win.runtime_ctrl = SimpleNamespace(_axis_panel=SimpleNamespace(
            single_cycle=True, state=SimpleNamespace(previous={})))
        # Reproduce the hidden debug tab's long folder name without starting
        # camera discovery or connecting to a machine.
        with patch("ui.shell.layout.ToolPage", return_value=W.QLabel("reference-path/" * 80)):
            build_main_window_ui(win)
        self.page = page = win.runtime_page
        page.axis_panel_mode = True
        page.btn_simulate_foot.hide()
        page.set_current_product("1937973")
        page.set_configured_camera_roles(["cam1", "cam2"])
        page.set_runtime_state("WaitingTrigger")
        page.set_permission_status("未锁定")
        page.set_runtime_status("message " * 80)
        page.set_active_camera_roles(["cam1", "cam2"])
        page.set_physical_camera_roles(["cam1"])
        page.set_physical_camera_bindings({"cam1": "DB2895220"})
        self.rows = [dict(camera_id="cam1", item_id="roi1", display_name="ROI 1",
                          status_kind="ok", status_text="OK", enabled=True)]
        page.set_inspection_items(self.rows)
        page.set_camera_results({"cam1": "OK"})
        win._set_sidebar_runtime_result = lambda result, detail: MainWindow._set_sidebar_runtime_result(
            win, result, detail)
        win.motion_bar.operationChanged.connect(
            lambda state, detail: MainWindow._update_axis_operation(win, state, detail))
        win.main_pages.setCurrentWidget(page)
        win.motion_bar.state = MotionProgress("test", "servo", "idle")
        win.motion_bar.show()
        win.resize(1310, 680)
        win.show()
        self.emit_stage("connecting")

    def emit_stage(self, stage, role=""):
        self.win.motion_bar.update_progress(
            MotionProgress("test", "servo", stage, role, (94071, 405670), (94071, 405670)))
        self.app.processEvents()

    def test_results_and_buttons_stay_inside_narrow_screen(self):
        self.emit_stage("error", "park")
        for width in (1366, 1310, 1280, 1024):
            self.win.resize(width, 675)
            self.app.processEvents()
            self.assertEqual(self.win.width(), width)
            right = self.page._body_splitter.widget(1)
            self.assertGreaterEqual(right.width(), 240)
            for widget in (right, self.page.lbl_panel_title, self.page.lbl_final_result,
                           self.win.motion_bar.recovery_button, self.win.motion_bar.alarm_button):
                self.assertTrue(widget.isVisible())
                x = widget.mapTo(self.win, QtCore.QPoint()).x()
                self.assertLessEqual(x + widget.width(), width)
            self.assertIn("message " * 30, self.page.lbl_footer_state.toolTip())

    def test_old_ok_not_shown_in_motion_or_on_unconfirmed_arrival(self):
        page = self.page
        MainWindow._update_axis_operation(self.win, "OK", "previous")
        page.set_camera_results({"cam1": "OK"})
        page.set_inspection_items(self.rows)
        self.assertEqual(page.lbl_final_result.text(), "OK")
        for stage in ("moving", "inspecting", "parking", "parked", "stopping", "error"):
            self.emit_stage(stage, "cam1" if stage in ("moving", "inspecting") else "park")
            page.set_runtime_state("WaitingTrigger")
            page.set_camera_results({"cam1": "OK"})
            page.set_inspection_items(self.rows)
            for label in (page.lbl_final_result, self.win.lbl_sidebar_runtime_result):
                self.assertIn(tr("runtime.no_unload"), label.text())
                self.assertNotIn("OK", label.text())
            self.assertNotEqual(page.lbl_run_indicator.text(), tr("runtime.unlocked"))
            self.assertNotEqual(page._item_indicators[0].lbl_result.text(), "OK")
            self.assertNotEqual(page._camera_section_headers["cam1"].lbl_result.text(), "OK")
        MainWindow._update_axis_operation(self.win, "INTERRUPTED", "curtain")
        self.assertEqual((page._ok_count_total, page._ng_count_total), (1, 0))
        self.emit_stage("recovered", "park")
        self.assertEqual(page.lbl_final_result.text(), tr("runtime.reinspect"))
        self.assertEqual((page._ok_count_total, page._ng_count_total), (1, 0))
        self.emit_stage("moving", "cam1")
        self.emit_stage("parking", "park")
        self.emit_stage("parked", "park")
        MainWindow._update_axis_operation(self.win, "OK", "complete")
        self.emit_stage("complete", "park")
        self.assertEqual(self.win.lbl_sidebar_runtime_result.text(), "OK")
        self.assertEqual((page._ok_count_total, page._ng_count_total), (2, 0))

"""Ordinary-station indicators with real Qt signals and a simulated tower."""
import os
import threading
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets as W

from application.runtime.controller import RuntimeController
from devices.tower_light_controller import TowerLightController
from ui.i18n import tr
from ui.shell.layout import build_main_window_ui
from ui.shell.main_window import MainWindow
from ui.window_common import connect_runtime_page


class _Signals(RuntimeController):
    def __init__(self):
        # Exercise production signal wiring without starting any hardware.
        QtCore.QObject.__init__(self)
        self.io_profile = "legacy"
        self._axis_panel = None


class OrdinaryDisplayTests(unittest.TestCase):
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
        self.ctrl = ctrl = win.runtime_ctrl = _Signals()
        with patch("ui.shell.layout.ToolPage", return_value=W.QLabel("Debug")):
            build_main_window_ui(win)
        self.page = page = win.runtime_page
        win.main_pages.setCurrentWidget(page)
        win.resize(1280, 680)
        connect_runtime_page(page, ctrl)
        self.phases = []
        self.results = []
        page.inspectionPhaseChanged.connect(lambda state, _: self.phases.append(state))
        ctrl.triggerResultReady.connect(lambda state, _: self.results.append(state))
        for signal in (page.inspectionPhaseChanged, ctrl.triggerResultReady):
            signal.connect(lambda state, detail: MainWindow._set_sidebar_runtime_result(win, state, detail))
        ctrl.productNameChanged.emit("TEST")
        page.set_configured_camera_roles(["cam1", "cam2"])
        page.set_active_camera_roles(["cam1", "cam2"])
        self.rows = [dict(camera_id=role, item_id=role, display_name="ROI 1", enabled=True,
                          status_kind="ng", status_text="NG", result="NG") for role in ("cam1", "cam2")]
        ctrl.inspectionItemsChanged.emit(self.rows)
        ctrl.cameraResultsChanged.emit({"cam1": "NG", "cam2": "NG"})
        win.show()
        self.app.processEvents()

    def test_pending_previous_result_multi_camera_and_counts(self):
        ctrl, page = self.ctrl, self.page
        self.assertEqual(self.win.lbl_sidebar_runtime_result.text(), tr("runtime.awaiting_inspection"))
        ctrl.triggerResultReady.emit("NG", "previous")
        self.assertTrue(page.lbl_ng_summary.text())
        ctrl.busyChanged.emit(True)
        for role in ("cam1", "cam2"):
            ctrl.previewCycleStarted.emit(role, "cycle-2")
        ctrl.runtimeStateChanged.emit("WaitingTrigger")
        ctrl.cameraResultsChanged.emit({"cam1": "-", "cam2": "-"})
        self.app.processEvents()
        self.assertEqual(self.phases, ["PENDING", "INSPECTING"])
        self.assertEqual(self.results, ["NG"])
        self.assertEqual((page._ok_count_total, page._ng_count_total), (0, 1))
        self.assertFalse(page.lbl_ng_summary.text())
        for label in (self.win.lbl_sidebar_runtime_result, page.lbl_final_result, page.lbl_run_indicator,
                      *(h.lbl_result for h in page._camera_section_headers.values()),
                      *(item.lbl_result for item in page._item_indicators)):
            self.assertEqual(label.text(), tr("runtime.inspecting"))
        ctrl.triggerResultReady.emit("OK", "done")
        ctrl.busyChanged.emit(False)
        self.app.processEvents()
        self.assertEqual((page._ok_count_total, page._ng_count_total), (1, 1))
        self.assertEqual(self.win.lbl_sidebar_runtime_result.text(), "OK")
        self.assertEqual(page.lbl_final_result.text(), "OK")
        ctrl.productNameChanged.emit("NEXT")
        self.assertEqual(self.win.lbl_sidebar_runtime_result.text(), tr("runtime.awaiting_inspection"))

    def test_worker_completion_and_failure_do_not_leave_inspecting_active(self):
        def trigger():
            self.ctrl.busyChanged.emit(True)
            self.ctrl.previewCycleStarted.emit("cam1", "run")
            self.ctrl.triggerResultReady.emit("OK", "")
            self.ctrl.busyChanged.emit(False)

        worker = threading.Thread(target=trigger)
        worker.start()
        worker.join()
        self.app.processEvents()
        self.assertEqual(self.win.lbl_sidebar_runtime_result.text(), "OK")
        self.ctrl.busyChanged.emit(True)
        self.ctrl.previewCycleStarted.emit("cam1", "failed")
        self.assertEqual(self.page.lbl_final_result.text(), tr("runtime.inspecting"))
        self.ctrl.busyChanged.emit(False)
        self.assertEqual(self.win.lbl_sidebar_runtime_result.text(), "ERROR")
        self.assertEqual((self.page._ok_count_total, self.page._ng_count_total), (1, 0))
        self.assertNotIn(tr("runtime.inspecting"), [w.lbl_result.text() for w in self.page._item_indicators])

    def test_axis_and_blocked_trigger_never_start_ordinary_indicator(self):
        self.ctrl.triggerResultReady.emit("BLOCKED", "NG")
        self.ctrl.busyChanged.emit(False)
        self.page.axis_panel_mode = True
        self.page.set_final_result("PARKING", "")
        self.ctrl.previewCycleStarted.emit("cam1", "axis")
        self.assertIn(tr("runtime.no_unload"), self.page.lbl_final_result.text())
        self.assertNotIn("INSPECTING", self.phases)


class InspectionLampTests(unittest.TestCase):
    def test_blink_stops_on_red_green_idle_off_retrigger_and_close(self):
        for command in ("show_ok", "show_ng", "enter_waiting", "all_off", "enter_inspecting", "close"):
            with self.subTest(command=command):
                io = Mock()
                lit = threading.Event()
                io.set_tower_light.side_effect = lambda **kw: lit.set() if kw.get("blue") else None
                tower = TowerLightController(io, ok_flash_ms=1000, ng_flash_ms=1000, ng_buzzer_ms=0)
                self.addCleanup(tower.close)
                tower._BLUE_HALF_PERIOD_S = .02
                tower.enter_inspecting()
                self.assertTrue(lit.wait(timeout=1))
                with tower._lock:
                    stale = tower._flash_timer
                if command == "enter_inspecting":
                    tower._BLUE_HALF_PERIOD_S = 1
                getattr(tower, command)()
                writes = io.set_tower_light.call_count
                # Even a callback already dispatched must not change the new indication.
                stale.function(*stale.args)
                time.sleep(.06)
                self.assertEqual(io.set_tower_light.call_count, writes)
                tower.close()

    def test_axis_profile_and_simulated_motion_stay_dark(self):
        for enabled, positioned in ((False, False), (True, True)):
            io = Mock()
            tower = TowerLightController(io, blink_while_inspecting=enabled)
            self.addCleanup(tower.close)
            tower.enter_inspecting(positioned=positioned)
            self.assertIsNone(tower._flash_timer)
            io.tower_all_off.assert_called_once()
            io.set_tower_light.assert_not_called()

import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets
from devices.m56_servo import SimDrive
from services.manual_motion import AxisSettings, ManualMotion, MotionSettingsStore
from ui.manual_motion_dialog import ManualMotionDialog


class ManualMotionTests(unittest.TestCase):
    def setUp(self):
        self.axes = [AxisSettings(lower=-1000, upper=1000, brake_wait_ms=0)] * 2
        self.motion = ManualMotion()
        self.motion.connect(self.axes, True)

    def ready(self):
        for i in range(2):
            self.motion.enable(i)
            self.motion.brake(i, True)

    def test_release_requires_enable_and_moves_require_release(self):
        with self.assertRaises(ValueError):
            self.motion.brake(0, True)
        self.motion.enable(0)
        with self.assertRaises(ValueError):
            self.motion.start_move({0: 100})
        self.assertEqual(self.motion.drives[0].fp_count, 0)

    def test_limits_validate_entire_pair_before_either_moves(self):
        self.ready()
        with self.assertRaises(ValueError):
            self.motion.start_move({0: 200, 1: 1001})
        self.assertEqual([d.fp_count for d in self.motion.drives], [0, 0])

    def test_absolute_move_and_teach(self):
        self.ready()
        self.motion.start_move({0: -200, 1: 300})
        self.assertEqual(self.motion.teach(), [-200, 300])
        self.motion.step(0, 1)
        self.assertEqual(self.motion.teach(), [-100, 300])

    def test_lost_reply_stops_both_axes_without_replaying(self):
        self.ready()
        self.motion.drives[0].lose_fp_reply = True
        with self.assertRaises(TimeoutError):
            self.motion.start_move({0: 500, 1: 500})
        self.assertEqual([d.fp_count for d in self.motion.drives], [1, 0])
        self.assertTrue(all(not d.moving for d in self.motion.drives))
        self.assertTrue(self.motion.fault)

    def test_stop_interrupts_move_and_keeps_absolute_position(self):
        self.ready()
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.motion.start_move, {0: 1000, 1: 1000})
            time.sleep(0.12)
            self.motion.cancel.set()
            with self.assertRaises(InterruptedError):
                future.result(timeout=3)
        self.assertTrue(all(not d.moving for d in self.motion.drives))
        self.assertGreater(self.motion.drives[0].pos, 0)
        with self.assertRaises(ValueError):
            self.motion.disconnect()
        for i in range(2):
            self.motion.brake(i, False)
        self.motion.disconnect()

    def test_points_are_per_product_and_simulation_is_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MotionSettingsStore(Path(tmp)/"machine.json", Path(tmp)/"A")
            store.save_axes(self.axes)
            store.save_point("cam4", [123, -456], False)
            store.save_point("cam4", [0, 0], True)
            loaded = MotionSettingsStore(store.machine_path, Path(tmp)/"A")
            self.assertEqual(loaded.points(False)["cam4"], [123, -456])
            self.assertEqual(loaded.points(True)["cam4"], [0, 0])
            self.assertEqual(loaded.axes(), self.axes)
            store.save_axes([replace(a, upper=8000) for a in self.axes], simulated=True)
            self.assertEqual(store.axes(), self.axes)
            self.assertEqual(store.axes(True)[0].upper, 8000)
            self.assertEqual(MotionSettingsStore(store.machine_path, Path(tmp)/"B").points(False), {})

    def test_second_connection_failure_closes_both_clients(self):
        first, second = SimDrive(), SimDrive()
        first.close, second.close = Mock(), Mock()
        second.verify = Mock(side_effect=ConnectionError("offline"))
        motion = ManualMotion(drive_factory=Mock(side_effect=[first, second]))
        with self.assertRaises(ConnectionError):
            motion.connect(self.axes, True)
        first.close.assert_called_once()
        second.close.assert_called_once()
        self.assertEqual(motion.drives, [])

    def test_runtime_trigger_is_blocked_by_manual_motion(self):
        from application.runtime.controller import RuntimeController
        runtime = SimpleNamespace(
            _trigger_lock=threading.RLock(),
            _manual_motion_active=True,
            statusMessageChanged=Mock(),
        )
        callback = Mock()
        result = RuntimeController._submit_trigger_task(runtime, callback, description="test")
        self.assertFalse(result)
        callback.assert_not_called()


class MotionDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_dialog_buttons_and_teaching_through_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            owner = QtWidgets.QMainWindow()
            owner.session = SimpleNamespace(product_dir=tmp, current_product="Demo")
            owner.runtime_ctrl = SimpleNamespace(logAppended=Mock())
            with patch("ui.manual_motion_dialog.writable_embedding_test_root", return_value=Path(tmp)):
                dialog = ManualMotionDialog(owner)
            dialog.show()
            self.app.processEvents()
            dialog.timer.stop()
            def finish():
                deadline = time.monotonic() + 4
                while dialog.future is not None and time.monotonic() < deadline:
                    dialog.tick()
                    self.app.processEvents()
                    time.sleep(0.01)
                self.assertIsNone(dialog.future)
            dialog.connect_axes()
            finish()
            for i in range(2):
                dialog.submit("enable", lambda i=i: dialog.motion.enable(i))
                finish()
                dialog.submit("release", lambda i=i: dialog.motion.brake(i, True))
                finish()
            time.sleep(0.21)
            dialog.targets[0].setValue(200)
            dialog.move_axis(0)
            finish()
            dialog.points.selectRow(3)
            dialog.teach()
            finish()
            self.assertEqual(dialog.saved_points["cam4"], [200, 0])
            self.assertTrue(dialog.stop_button.isVisible())
            self.assertEqual(dialog.points.rowCount(), 4)
            dialog.auto_mode.setCurrentIndex(dialog.auto_mode.findData("simulation"))
            dialog.save_auto_mode()
            self.assertEqual(dialog.store.automatic_mode(), "simulation")
            drives = list(dialog.motion.drives)
            # A close during a read must queue stop/hold/disconnect, not discard the worker.
            dialog.tick()
            dialog.close()
            finish()
            self.assertTrue(dialog.closed)
            self.assertTrue(all(not d.released and not d.moving for d in drives))
            self.assertFalse(dialog.motion.drives)
            owner.close()

    def test_close_failure_keeps_dialog_and_connection_for_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            owner = QtWidgets.QMainWindow()
            owner.session = SimpleNamespace(product_dir=tmp, current_product="Demo")
            owner.runtime_ctrl = SimpleNamespace(logAppended=Mock())
            with patch("ui.manual_motion_dialog.writable_embedding_test_root", return_value=Path(tmp)):
                dialog = ManualMotionDialog(owner)
            dialog.timer.stop()
            dialog.motion.connect(dialog.store.axes(True), True)
            drive = dialog.motion.drives[0]
            original = drive.brake
            drive.brake = Mock(side_effect=ConnectionError("brake unknown"))
            dialog.done(0)
            deadline = time.monotonic() + 3
            while dialog.future is not None and time.monotonic() < deadline:
                dialog.tick()
                time.sleep(0.01)
            self.assertFalse(dialog.closed)
            self.assertTrue(dialog.motion.drives)
            self.assertIn("brake unknown", dialog.log.toPlainText())
            drive.brake = original
            dialog.motion.safe_close()
            dialog.done(0)
            owner.close()


if __name__ == "__main__":
    unittest.main()

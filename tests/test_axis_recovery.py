"""Offline recovery tests. Neither the I/O polling threads nor real drives are started."""
import json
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
from PySide6 import QtWidgets

from application.runtime.axis_panel import AxisPanel
from application.runtime.axis_recovery import AxisRecovery
from application.runtime.motion import begin_manual_motion, end_manual_motion
from devices.io_mapping import IoMapping
from devices.m56_servo import ALARM_RESET, STO_ALARM, SimDrive
from services.machine_io import inputs, mapping_path
from services.manual_motion import AxisSettings, ManualMotion, MotionSettingsStore
from ui.axis_recovery_dialog import AxisRecoveryDialog

READY = (1 << 3) | (1 << 5) | (1 << 6)
ROOT = Path(__file__).resolve().parents[1]


class TestDrive(SimDrive):
    al = 0
    fail_reset = False
    fail_hold = False
    on_move = None

    def __init__(self, host):
        super().__init__(host)
        self.writes = []
        self.closed = False

    def snapshot(self):
        s = super().snapshot()
        return replace(s, al=self.al, sc=s.sc | (0 if self.moving else 1 << 18) | (4 if self.al else 0))

    def opcode(self, code):
        self.writes.append(code)
        if code == ALARM_RESET:
            if self.fail_reset:
                raise TimeoutError("清警响应丢失")
            self.al = 0
        else:
            super().opcode(code)
            if code == 0x67 and self.on_move:
                self.on_move()

    def brake(self, release, closed_releases):
        self.writes.append("release" if release else "hold")
        if not release and self.fail_hold:
            raise RuntimeError("抱闸失败")
        super().brake(release, closed_releases)

    def close(self):
        self.closed = True


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        product = Path(tmp) / "TEST"
        product.mkdir()
        self.store = MotionSettingsStore(Path(tmp) / "axes.json", product)
        self.axes = [AxisSettings(host=f"test-{i}", lower=-1000, upper=1000, brake_wait_ms=0)
                     for i in (1, 2)]
        self.store.save_axes(self.axes)
        self.store.save_automatic_mode("servo")
        self.store.save_park_point([80, -60], False)
        self.enterContext(patch("application.runtime.axis_recovery.settings_for_runtime", return_value=self.store))
        cfg = json.loads(mapping_path(ROOT, "axis").read_text(encoding="utf8"))
        cfg["axis_trigger_mode"] = "start_or_pedal"
        self.io = Mock(is_open=True, mapping=IoMapping.from_dict(cfg))
        self.drives = [TestDrive(a.host) for a in self.axes]
        self.motion = ManualMotion(drive_factory=Mock(side_effect=self.drives))
        self.motion.fault = "上轮光栅中断"
        self.motion.cancel.set()
        self.rt = SimpleNamespace(
            _trigger_lock=threading.RLock(), _trigger_future=None, _manual_motion_active=False, _busy=False,
            _session=SimpleNamespace(product_dir=product), _axis_motion=self.motion,
            _axis_stop_requested=threading.Event(), _axis_runtime_workspace=True, _io_controller=self.io,
            io_profile="axis", _permission_manager=SimpleNamespace(is_locked=False),
            logAppended=Mock(), motionProgress=Mock(), _panelStart=Mock(), ngBoxSignalChanged=Mock())
        self.panel = self.rt._axis_panel = AxisPanel(self.rt, self.io)
        self.panel.armed = True
        self.poll(READY)
        self.assertFalse(begin_manual_motion(self.rt))
        self.addCleanup(end_manual_motion, self.rt)
        self.session = AxisRecovery(self.rt)
        self.addCleanup(self.session.close)

    def poll(self, word):
        self.io.board.read_di_word.return_value = word
        self.panel.poll(inputs(self.io), time.monotonic())

    def test_alarm_reset_and_move_are_separate_and_never_start_inspection(self):
        for drive in self.drives:
            drive.al = STO_ALARM
        start, target, detail = self.session.read()
        self.assertEqual((start, target), ((0, 0), (80, -60)))
        self.assertIn("STO", detail)
        with self.assertRaises(RuntimeError):
            self.session.park()
        self.assertFalse(any(d.writes for d in self.drives))
        self.session.acknowledge()
        self.assertTrue(all(d.writes == [ALARM_RESET] for d in self.drives))
        self.session.park()
        self.assertTrue(self.session.completed)
        self.assertEqual([d.pos for d in self.drives], [80, -60])
        for drive in self.drives:
            self.assertEqual(drive.writes, [ALARM_RESET, 0x9f, "release", 0x67, 0xe2, "hold"])
            self.assertTrue(drive.closed)
        self.assertFalse(self.motion.fault)
        self.assertFalse(self.motion.drives)
        self.rt._panelStart.emit.assert_not_called()
        self.assertEqual(self.rt.motionProgress.emit.call_args.args[0].stage, "recovered")

    def test_already_at_park_no_enable_release_or_reset(self):
        self.store.save_park_point([0, 0], False)
        self.session.read()
        self.session.acknowledge()
        self.session.park()
        self.assertTrue(all(d.writes == [0xe2, "hold"] for d in self.drives))

    def test_held_pedal_after_parking_cannot_restart_until_a_fresh_press(self):
        self.store.save_park_point([0, 0], False)
        self.session.read()
        self.session.acknowledge()
        self.session.park()
        self.poll(READY | 1)
        self.session.close()
        end_manual_motion(self.rt)
        now = time.monotonic()
        for i, word in enumerate([READY | 1, READY | 1, READY, READY, READY | 1, READY | 1]):
            self.rt._panelStart.emit.assert_not_called()
            self.io.board.read_di_word.return_value = word
            self.panel.poll(inputs(self.io), now + i * 0.1)
        self.rt._panelStart.emit.assert_called_once()
        self.assertEqual(self.panel.pending.source, "foot_switch")

    def test_busy_cycle_is_not_taken_over(self):
        end_manual_motion(self.rt)
        self.panel.active = True
        self.assertTrue(begin_manual_motion(self.rt))
        self.assertFalse(self.rt._manual_motion_active)
        self.motion.drive_factory.assert_not_called()

    def test_cannot_reconnect_over_an_unresolved_stop(self):
        self.motion.drives = self.drives.copy()
        with self.assertRaisesRegex(RuntimeError, "连接尚未关闭"):
            self.session.read()
        self.session.close()
        self.assertFalse(any(d.closed or d.writes for d in self.drives))

    def test_cancel_after_review_retains_the_previous_fault(self):
        self.session.read()
        self.session.acknowledge()
        self.session.cancel()
        with self.assertRaises(InterruptedError):
            self.session.park()
        self.session.close()
        self.assertTrue(all(d.closed and not d.writes for d in self.drives))
        self.assertEqual(self.motion.fault, "上轮光栅中断")

    def test_unsafe_or_held_inputs_and_ng_lock_prevent_any_connection(self):
        for word in (READY ^ 64, READY ^ 32, READY ^ 8, READY | 1, READY | 4):
            self.io.board.read_di_word.return_value = word
            with self.assertRaises((RuntimeError, InterruptedError)):
                AxisRecovery(self.rt).read()
        self.io.board.read_di_word.return_value = READY
        self.rt._permission_manager.is_locked = True
        with self.assertRaisesRegex(RuntimeError, "NG"):
            self.session.read()
        self.motion.drive_factory.assert_not_called()

    def test_requires_real_taught_target_in_limits(self):
        self.store.points_path.write_text('{"automatic_mode":"servo"}', encoding="utf8")
        self.store.save_park_point([10, 20], True)
        with self.assertRaisesRegex(ValueError, "未示教"):
            AxisRecovery(self.rt).read()
        self.store.save_park_point([10, 1001], False)
        with self.assertRaisesRegex(ValueError, "软限位"):
            AxisRecovery(self.rt).read()
        self.motion.drive_factory.assert_not_called()

    def test_position_loss_cannot_be_acknowledged(self):
        self.drives[0].al = 1 << 25
        with self.assertRaisesRegex(RuntimeError, "绝对位置"):
            self.session.read()
        self.assertFalse(any(d.writes for d in self.drives))

    def test_either_drive_missing_zero_speed_is_rejected_even_without_an_alarm(self):
        second = self.drives[1]
        sample = second.snapshot()
        second.snapshot = Mock(return_value=replace(sample, sc=sample.sc & ~(1 << 18)))
        with self.assertRaisesRegex(RuntimeError, "轴2未确认零速"):
            self.session.read()
        self.assertFalse(any(d.writes for d in self.drives))

    def test_changed_position_before_move_is_rejected(self):
        self.session.read()
        self.session.acknowledge()
        self.drives[1].pos += 1
        with self.assertRaisesRegex(RuntimeError, "已变化"):
            self.session.park()
        self.assertFalse(any(d.writes for d in self.drives))

    def test_stale_alarm_approval_is_rejected_even_if_inputs_are_restored(self):
        self.drives[0].al = STO_ALARM
        self.session.read()
        self.poll(READY | 1)
        self.poll(READY)
        with self.assertRaises(InterruptedError):
            self.session.acknowledge()
        self.assertFalse(any(d.writes for d in self.drives))
        self.rt._panelStart.emit.assert_not_called()

    def test_alarm_reset_failure_never_retries_or_moves(self):
        self.drives[0].al = STO_ALARM
        self.drives[0].fail_reset = True
        self.session.read()
        with self.assertRaisesRegex(RuntimeError, "未重发"):
            self.session.acknowledge()
        with self.assertRaises(RuntimeError):
            self.session.park()
        self.assertEqual(self.drives[0].writes, [ALARM_RESET])
        self.assertFalse(self.drives[1].writes)

    def test_reteach_during_confirmation_invalidates_return(self):
        self.session.read()
        self.session.acknowledge()
        self.store.save_park_point([20, 30], False)
        with self.assertRaisesRegex(RuntimeError, "已变化"):
            self.session.park()
        self.assertFalse(any(d.writes for d in self.drives))

    def test_interrupted_move_stops_and_holds_both_no_replay(self):
        self.session.read()
        self.session.acknowledge()
        self.drives[0].on_move = lambda: self.poll(READY ^ 64)
        with self.assertRaises(InterruptedError):
            self.session.park()
        self.assertEqual([d.fp_count for d in self.drives], [1, 0])
        self.assertTrue(all(d.closed and d.writes[-2:] == [0xe2, "hold"] for d in self.drives))
        self.assertTrue(self.motion.fault)
        self.assertFalse(self.session.completed)

    def test_stop_before_second_axis_dispatch_and_lost_response_are_not_retried(self):
        self.session.read()
        self.session.acknowledge()
        self.drives[0].lose_fp_reply = True
        with self.assertRaises(TimeoutError):
            self.session.park()
        self.assertEqual([d.fp_count for d in self.drives], [1, 0])
        self.assertTrue(all(d.closed and d.writes[-2:] == [0xe2, "hold"] for d in self.drives))
        self.assertFalse(self.session.completed)

    def test_cancel_after_first_axis_dispatch_stops_the_pair(self):
        self.session.read()
        self.session.acknowledge()
        self.drives[0].on_move = self.session.cancel
        with self.assertRaises(InterruptedError):
            self.session.park()
        self.assertEqual([d.fp_count for d in self.drives], [1, 0])
        self.assertTrue(all(d.closed and d.writes[-2:] == [0xe2, "hold"] for d in self.drives))

    def test_failed_brake_keeps_both_connections_for_manual_review(self):
        self.store.save_park_point([0, 0], False)
        self.drives[0].fail_hold = True
        self.session.read()
        self.session.acknowledge()
        with self.assertRaisesRegex(RuntimeError, "抱闸未确认"):
            self.session.park()
        self.session.close()
        self.assertTrue(self.motion.fault)
        self.assertEqual(self.motion.drives, self.drives)
        self.assertFalse(any(d.closed for d in self.drives))

    def test_dialog_requires_two_distinct_confirmations(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        owner = QtWidgets.QWidget()
        owner._require_permission = Mock(return_value=True)
        self.addCleanup(owner.deleteLater)
        executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        dialog = AxisRecoveryDialog(owner, self.session, executor)
        self.drives[0].al = STO_ALARM
        dialog.submit(self.session.read)
        dialog.show()
        for phase in ("review", "ready", "finished"):
            deadline = time.monotonic() + 4
            while dialog.future and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.005)
            self.assertEqual(dialog.phase, phase, dialog.status.text())
            if phase == "finished":
                break
            self.assertFalse(dialog.confirm.isEnabled())
            self.assertFalse(dialog.check.isChecked())
            self.assertEqual(self.drives[0].writes, [] if phase == "review" else [ALARM_RESET])
            dialog.check.click()
            dialog.confirm.click()
        self.assertTrue(self.session.completed, dialog.status.text())
        owner._require_permission.assert_called_once_with("runtime.run", "双轴移到避让点")
        dialog.close()

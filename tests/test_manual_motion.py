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
from devices.m56_servo import STO_ALARM, STO_MOTION_ALARM, RealDrive, SimDrive, alarm_text
from services.manual_motion import AxisSettings, ManualMotion, MotionSettingsStore
from ui.manual_motion_dialog import ManualMotionDialog


def alarm_drive(motion, index=0):
    drive = motion.drives[index]
    idle = drive.snapshot()
    drive.snapshot = Mock(return_value=replace(idle, al=0x20020000, sc=0x00060004))
    drive.alarm_detail = Mock(return_value=1 << 24)
    def reset(code):
        if code == 0xBA:
            drive.snapshot.return_value = idle
    drive.opcode = Mock(side_effect=reset)
    return drive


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

    def test_enable_rejects_positive_feedback_returned_after_deadline(self):
        drive = self.motion.drives[0]
        drive.opcode = Mock(wraps=drive.opcode)
        # Even a successful read must be rejected if the I/O took too long.
        with patch("services.manual_motion.time.perf_counter", side_effect=[1.0, 1.01, 1.51]):
            with self.assertRaisesRegex(TimeoutError, "轴1使能确认超时"):
                self.motion.enable(0)
        drive.opcode.assert_called_once_with(0x9f)
        self.assertFalse(any(self.motion.released))

    def test_enable_does_not_retry_after_communication_failure(self):
        drive = self.motion.drives[0]
        for failure in ("write", "read"):
            with self.subTest(failure=failure):
                idle = self.motion.drives[1].snapshot()
                drive.snapshot = Mock(side_effect=[idle, ConnectionError("read")])
                drive.opcode = Mock(side_effect=ConnectionError("write") if failure == "write" else None)
                with self.assertRaisesRegex(ConnectionError, failure):
                    self.motion.enable(0)
                drive.opcode.assert_called_once_with(0x9f)
                self.assertEqual(drive.snapshot.call_count, 1 if failure == "write" else 2)

    def test_enable_never_waits_on_fault_loss_of_ready_movement_or_lost_enable(self):
        drive = self.motion.drives[0]
        idle = drive.snapshot()
        for initial, change in (
            (idle, dict(sc=idle.sc | 4)), (idle, dict(al=STO_ALARM)),
            (idle, dict(sc=8)), (idle, dict(sc=idle.sc | 16)),
            (idle, dict(sc=idle.sc | 32)), (idle, dict(ip=1001)),
            (replace(idle, sc=idle.sc | 1), dict(sc=idle.sc)),
        ):
            with self.subTest(change=change):
                drive.snapshot = Mock(side_effect=[initial, replace(idle, **change)])
                drive.opcode = Mock()
                with patch.object(self.motion.cancel, "wait", side_effect=AssertionError("unexpected wait")):
                    with self.assertRaises(ValueError):
                        self.motion.enable(0)
                drive.opcode.assert_called_once_with(0x9f)

    def test_enable_check_is_cancellable_and_does_not_accept_late_recovery(self):
        drive = self.motion.drives[0]
        drive.opcode = Mock()
        def stop(wait):
            self.motion.cancel.set()
            drive.enabled = True
            return True
        with patch.object(self.motion.cancel, "wait", side_effect=stop):
            with self.assertRaises(InterruptedError):
                self.motion.enable(0)
        drive.opcode.assert_called_once_with(0x9f)
        self.assertFalse(any(self.motion.released))

    def test_sto_reset_keeps_alarm_and_drive_state_checks(self):
        drive = self.motion.drives[0]
        idle = drive.snapshot()
        drive.opcode = Mock()
        for alarm, state, message in (
            (1, idle.sc, "AL=00000001"),
            (STO_ALARM | 1, idle.sc, "AL=00020001"),
            (STO_ALARM, idle.sc | 1, "需静止且未使能"),
            (STO_ALARM, idle.sc | 16, "需静止且未使能"),
        ):
            with self.subTest(alarm=alarm, state=state):
                drive.snapshot = Mock(return_value=replace(idle, al=alarm, sc=state))
                with self.assertRaisesRegex(ValueError, message):
                    self.motion.reset_sto(0)
                drive.opcode.assert_not_called()
        drive.snapshot = Mock(side_effect=[replace(idle, al=STO_ALARM), idle])
        self.motion.reset_sto(0)
        drive.opcode.assert_called_once_with(0xBA)

    def test_limits_validate_entire_pair_before_either_moves(self):
        self.ready()
        with self.assertRaises(ValueError):
            self.motion.start_move({0: 200, 1: 1001})
        self.assertEqual([d.fp_count for d in self.motion.drives], [0, 0])

    def test_m56s_reads_alarm_detail_as_unsigned_pair(self):
        drive = RealDrive.__new__(RealDrive)
        drive.read = Mock(return_value=[0x0200, 0])
        self.assertEqual(drive.alarm_detail(), 1 << 25)
        drive.read.assert_called_once_with(66, 2)

    def test_load_warning_and_motion_fault_are_not_sto(self):
        drive = alarm_drive(self.motion)
        sample = replace(drive.snapshot(), al=0x20002000, sc=0x00060204)
        drive.snapshot.return_value = sample
        self.assertEqual(sample.alarm_reason, "电机重载保护 + 电机动作异常保护")
        self.assertIn("伺服未就绪", sample.state_text)
        self.assertIn("故障 · 警告", sample.state_text)
        self.assertNotIn("STO", sample.alarm_reason)
        for index in (0, 1):
            with self.assertRaisesRegex(ValueError, "轴1 电机重载保护.*使能前.*未发送使能指令.*AL=20002000"):
                self.motion.enable(index)
        with self.assertRaisesRegex(ValueError, "仅支持单一 STO"):
            self.motion.reset_sto(0)
        review = self.motion.review_alarm(0)
        self.assertIn("电机重载保护 + 电机堵转保护", review.description)
        drive.opcode.assert_not_called()
        self.assertFalse(self.motion.drives[1].enabled)

    def test_display_auxiliary_read_is_cached_but_not_used_for_motion(self):
        drive = alarm_drive(self.motion)
        drive.snapshot.return_value = replace(drive.snapshot(), al=0x20002000, sc=0x00060204)
        for _ in range(4):
            sample = self.motion.display_snapshots()[0]
            self.assertEqual(sample.alarm_reason, "电机重载保护 + 电机堵转保护")
        drive.alarm_detail.assert_called_once_with()
        self.assertIsNone(self.motion.snapshots()[0].alarm_aux)
        drive.alarm_detail.return_value = 1 << 25
        sample = self.motion.display_snapshots(refresh=0)[0]
        self.assertEqual(sample.alarm_reason, "电机重载保护 + 电机防撞保护")
        drive.snapshot.return_value = replace(sample, al=0x20000000, sc=0x60004, alarm_aux=None)
        drive.alarm_detail.side_effect = TimeoutError("aux timeout")
        self.assertEqual(self.motion.display_snapshots()[0].alarm_reason, "电机动作异常保护")
        self.assertEqual(drive.alarm_detail.call_count, 3)
        self.assertIn("未定义报警位 6", alarm_text(1<<6))
        self.assertEqual(alarm_text(1<<31), "回原点参数配置错误")
        self.assertEqual(alarm_text(1<<3, 1<<24), "过温")
        self.assertEqual(alarm_text(1<<3, 1<<7), "电机过温")
        drive.opcode.assert_not_called()

    def test_detect_alarm_after_enable_separately_from_preexisting_alarm(self):
        drive = self.motion.drives[0]
        idle = drive.snapshot()
        drive.snapshot = Mock(side_effect=[idle, replace(idle, al=0x20002000, sc=0x60204)])
        drive.opcode = Mock()
        with self.assertRaisesRegex(ValueError, "电机重载保护.*发出轴1使能指令后检测到"):
            self.motion.enable(0)
        drive.opcode.assert_called_once_with(0x9f)

    def test_manual_combination_requires_one_confirmation_and_does_not_restart(self):
        for i, auxiliary, message in [(0, 1 << 24, "堵转"), (1, 1 << 25, "防撞")]:
            drive = alarm_drive(self.motion, i)
            drive.alarm_detail.return_value = auxiliary
            with self.assertRaisesRegex(ValueError, "单一 STO"):
                self.motion.reset_sto(i)
            review = self.motion.review_alarm(i)
            self.assertIn(message, review.description)
            drive.opcode.assert_not_called()
            self.motion.reset_alarms(review)
            with self.assertRaisesRegex(ValueError, "重新确认"):
                self.motion.reset_alarms(review)
            drive.opcode.assert_called_once_with(0xBA)
            self.assertFalse(any(d.enabled or d.released or d.fp_count for d in self.motion.drives))

    def test_clear_all_confirms_both_drive_codes_and_never_enables(self):
        first, second = (alarm_drive(self.motion, i) for i in (0, 1))
        first.snapshot.return_value = replace(first.snapshot(), al=0x20002000, sc=0x60204)
        second.snapshot.return_value = replace(second.snapshot(), al=0x20000000)
        second.alarm_detail.return_value = 1 << 25
        review = self.motion.review_alarm()
        self.assertEqual(review.axes, "轴1、轴2")
        self.assertIn("电机重载保护 + 电机堵转保护", review.description)
        self.assertIn("轴2 · 电机防撞保护", review.description)
        for drive in (first, second):
            drive.opcode.assert_not_called()
        result = self.motion.reset_alarms(review)
        for drive in (first, second):
            drive.opcode.assert_called_once_with(0xba)
        self.assertTrue(all(not s.al and not s.sc & 1 for s in result))
        self.assertFalse(any(self.motion.released))

    def test_clear_individual_stall_and_other_defined_alarm(self):
        first, second = (alarm_drive(self.motion, i) for i in (0, 1))
        first.snapshot.return_value = replace(first.snapshot(), al=0x20000000)
        second.snapshot.return_value = replace(second.snapshot(), al=1)
        self.motion.reset_alarms(self.motion.review_alarm(0))
        first.opcode.assert_called_once_with(0xba)
        second.opcode.assert_not_called()
        review = self.motion.review_alarm()
        self.assertIn("轴2 · 位置误差超限", review.description)
        self.motion.reset_alarms(review)
        second.opcode.assert_called_once_with(0xba)
        first.opcode.assert_called_once_with(0xba)

    def test_clear_all_stops_on_changed_aux_or_io_loss_between_axes(self):
        for failure in (1 << 25, ConnectionError("read failed")):
            with self.subTest(failure=failure):
                first, second = (alarm_drive(self.motion, i) for i in (0, 1))
                review = self.motion.review_alarm()
                second.alarm_detail.side_effect = [1 << 24, failure]
                with self.assertRaisesRegex(RuntimeError, "轴1已清除，轴2未确认清除"):
                    self.motion.reset_alarms(review)
                first.opcode.assert_called_once_with(0xba)
                second.opcode.assert_not_called()
                with self.assertRaisesRegex(ValueError, "重新确认"):
                    self.motion.reset_alarms(review)

    def test_clear_all_refuses_unknown_or_enabled_drive_before_any_write(self):
        first, second = (alarm_drive(self.motion, i) for i in (0, 1))
        original = second.snapshot()
        for fault in (replace(original, al=1 << 8), replace(original, sc=0x60005),
                      replace(original, sc=0x20004), replace(original, al=0)):
            second.snapshot.return_value = fault
            with self.assertRaises(ValueError):
                self.motion.review_alarm()
            first.opcode.assert_not_called()
            second.opcode.assert_not_called()

    def test_warning_alone_after_reset_is_not_success(self):
        drive = alarm_drive(self.motion)
        review = self.motion.review_alarm()
        def warning(code):
            drive.snapshot.return_value = replace(drive.snapshot(), al=0, sc=0x60200)
        drive.opcode.side_effect = warning
        with self.assertRaisesRegex(RuntimeError, "警告"):
            self.motion.reset_alarms(review)
        drive.opcode.assert_called_once_with(0xba)

    def test_manual_alarm_revalidates_before_writing(self):
        drive = alarm_drive(self.motion)
        alarm = drive.snapshot.return_value
        for changed in [replace(alarm, al=0), replace(alarm, al=STO_ALARM),
                        replace(alarm, al=STO_MOTION_ALARM | 1), replace(alarm, ip=100),
                        replace(alarm, sc=4), replace(alarm, sc=alarm.sc | 1),
                        replace(alarm, sc=alarm.sc | 16), replace(alarm, sc=alarm.sc | 32)]:
            drive.snapshot.return_value = alarm
            review = self.motion.review_alarm(0)
            drive.snapshot.return_value = changed
            with self.assertRaises(ValueError):
                self.motion.reset_alarms(review)
        drive.snapshot.return_value = alarm
        for aux in (0, 1 << 25, (1 << 24) | 1):
            drive.alarm_detail.return_value = 1 << 24
            review = self.motion.review_alarm(0)
            drive.alarm_detail.return_value = aux
            with self.assertRaises(ValueError):
                self.motion.reset_alarms(review)
        drive.alarm_detail.return_value = 1 << 24
        self.motion.drives[1].goal = 500
        self.motion.drives[1].moving = True
        with self.assertRaisesRegex(ValueError, "两轴静止"):
            self.motion.review_alarm(0)
        drive.opcode.assert_not_called()

    def test_manual_combination_interlock_loss_cancels_even_after_recovery(self):
        drive = alarm_drive(self.motion)
        self.motion.simulated = False
        with self.assertRaisesRegex(RuntimeError, "安全输入"):
            self.motion.review_alarm(0)
        self.motion.guard = Mock(return_value=0)
        review = self.motion.review_alarm(0)
        self.motion.guard.return_value = 1
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.motion.reset_alarms(review)
        review = self.motion.review_alarm(0)
        self.motion.cancel.set()
        with self.assertRaises(InterruptedError):
            self.motion.reset_alarms(review)
        drive.opcode.assert_not_called()

    def test_alarm_reset_does_not_replay_on_lost_ack_or_report_false_success(self):
        for failed in (TimeoutError("lost"), None):
            drive = alarm_drive(self.motion)
            review = self.motion.review_alarm(0)
            drive.opcode.side_effect = failed
            with self.assertRaisesRegex(RuntimeError, "未重发"):
                self.motion.reset_alarms(review)
            with self.assertRaisesRegex(ValueError, "重新确认"):
                self.motion.reset_alarms(review)
            drive.opcode.assert_called_once_with(0xBA)

    def test_alarm_reset_verifies_readback_without_sending_other_commands(self):
        for changed in ("enabled", "new_fault", "pending"):
            drive = alarm_drive(self.motion)
            review = self.motion.review_alarm(0)
            initial = drive.snapshot.return_value
            clear = replace(initial, al=0, sc=0x00068008)
            states = {"enabled": [replace(clear, sc=clear.sc | 1)],
                      "new_fault": [replace(initial, al=1)],
                      "pending": [initial, clear]}
            drive.opcode.side_effect = None
            drive.snapshot.side_effect = [initial, *states[changed]]
            if changed == "pending":
                self.motion.reset_alarms(review)
            else:
                with self.assertRaisesRegex(RuntimeError, "未重发"):
                    self.motion.reset_alarms(review)
            drive.opcode.assert_called_once_with(0xBA)
            drive.snapshot.side_effect = None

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

    def test_default_servo_loads_real_settings_without_connecting_or_changing_product(self):
        with tempfile.TemporaryDirectory() as tmp:
            owner = QtWidgets.QMainWindow()
            owner.session = SimpleNamespace(product_dir=tmp, current_product="Demo")
            owner.runtime_ctrl = SimpleNamespace(logAppended=Mock())
            store = MotionSettingsStore(Path(tmp) / "config" / "motion_axes.json", tmp)
            axes = [AxisSettings(host=f"test-{i}", lower=-100, upper=100) for i in (1, 2)]
            store.save_axes(axes)
            store.save_point("cam1", [10, 20], False)
            store.save_point("cam1", [30, 40], True)
            store.save_park_point([50, 60], False)
            store.save_automatic_mode("simulation")
            with patch("ui.manual_motion_dialog.writable_embedding_test_root", return_value=Path(tmp)), \
                    patch.object(ManualMotion, "connect") as connect:
                dialog = ManualMotionDialog(owner)
                dialog.timer.stop()
                try:
                    dialog.tick()
                    self.assertEqual(dialog.mode.currentText(), "实体伺服")
                    self.assertEqual(dialog.settings(), axes)
                    self.assertEqual(dialog.saved_points["cam1"], [10, 20])
                    self.assertEqual(dialog.park_target, (50, 60))
                    self.assertTrue(dialog.connect_button.isEnabled())
                    dialog.mode.setCurrentText("离线模拟")
                    self.assertEqual(dialog.saved_points["cam1"], [30, 40])
                    self.assertIsNone(dialog.park_target)
                    self.assertEqual(dialog.auto_mode.currentData(), "simulation")
                    self.assertEqual(store.automatic_mode(), "simulation")
                    connect.assert_not_called()
                finally:
                    dialog.done(0)
                    owner.close()

    def test_connected_simulation_keeps_its_mode_and_live_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            owner = QtWidgets.QMainWindow()
            owner.session = SimpleNamespace(product_dir=tmp, current_product="Demo")
            motion = ManualMotion()
            axes = [AxisSettings(lower=-50, upper=50)] * 2
            motion.connect(axes, True)
            owner.runtime_ctrl = SimpleNamespace(logAppended=Mock(), _axis_motion=motion)
            with patch("ui.manual_motion_dialog.writable_embedding_test_root", return_value=Path(tmp)):
                dialog = ManualMotionDialog(owner)
            dialog.timer.stop()
            try:
                self.assertEqual(dialog.mode.currentText(), "离线模拟")
                self.assertFalse(dialog.mode.isEnabled())
                self.assertEqual(dialog.settings(), axes)
            finally:
                motion.close_connections()
                dialog.done(0)
                owner.close()

    def test_clear_without_alarm_reports_each_axis_once_and_sends_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            owner = QtWidgets.QMainWindow()
            owner.session = SimpleNamespace(product_dir=tmp, current_product="Demo")
            owner.runtime_ctrl = SimpleNamespace(logAppended=Mock())
            with patch("ui.manual_motion_dialog.writable_embedding_test_root", return_value=Path(tmp)):
                dialog = ManualMotionDialog(owner)
            dialog.timer.stop()
            dialog.motion.connect(dialog.store.axes(True), True)
            dialog.update_controls()
            buttons = [b for b in dialog.command_buttons if b.text() == "清除报警"]
            self.assertEqual(len(buttons), 2)
            try:
                for i, button in enumerate(buttons):
                    owner.runtime_ctrl.logAppended.emit.reset_mock()
                    with patch.object(SimDrive, "opcode") as opcode:
                        button.click()
                        dialog.future.exception(timeout=2)
                        dialog.tick()
                        opcode.assert_not_called()
                    message = f"轴{i + 1}：当前无报警，无需清除。"
                    owner.runtime_ctrl.logAppended.emit.assert_called_once_with(f"[motion] {message}")
                    self.assertTrue(dialog.log.toPlainText().endswith(message))
            finally:
                dialog.motion.close_connections()
                dialog.done(0)
                owner.close()

    def test_overload_displays_and_logs_transitions_and_never_sends_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            owner = QtWidgets.QMainWindow()
            owner.session = SimpleNamespace(product_dir=tmp, current_product="Demo")
            owner.runtime_ctrl = SimpleNamespace(logAppended=Mock())
            with patch("ui.manual_motion_dialog.writable_embedding_test_root", return_value=Path(tmp)):
                dialog = ManualMotionDialog(owner)
            dialog.timer.stop()
            dialog.motion.connect(dialog.store.axes(True), True)
            drive = alarm_drive(dialog.motion)
            drive.snapshot.return_value = replace(drive.snapshot(), al=0x20002000, sc=0x60204)
            def poll():
                dialog.tick()
                dialog.future.result(timeout=2)
                dialog.tick()
            try:
                poll()
                poll()
                self.assertEqual(dialog.log.toPlainText().count("轴报警 ·"), 1)
                self.assertIn("电机重载保护 + 电机堵转保护", dialog.status_labels[0].text())
                self.assertIn("AL=20002000", dialog.status_labels[0].toolTip())
                self.assertNotIn("20002000", dialog.status_labels[0].text())
                self.assertEqual(dialog.reset_buttons[0].text(), "清除报警")
                drive.alarm_detail.return_value = 1 << 25
                dialog.reset_buttons[0].click()
                dialog.future.result(timeout=2)
                dialog.tick()
                self.assertIn("防撞保护", dialog.alarm_text.text())
                self.assertFalse(dialog.reset_accept.isEnabled())
                dialog.reset_cancel.click()
                drive.snapshot.return_value = replace(drive.snapshot(), al=0x20000000, sc=0x60004)
                poll()
                self.assertNotIn("重载保护", dialog.status_labels[0].text())
                drive.snapshot.return_value = replace(drive.snapshot(), al=0, sc=0x68009)
                poll()
                self.assertTrue(dialog.alarm_banner.isHidden())
                self.assertIn("轴1 当前无报警", dialog.log.toPlainText())
                drive.opcode.assert_not_called()
            finally:
                dialog.motion.close_connections()
                dialog.done(0)
                owner.close()

    def test_combined_alarm_review_is_read_only_until_checked_and_confirmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            owner = QtWidgets.QMainWindow()
            owner.session = SimpleNamespace(product_dir=tmp, current_product="Demo")
            owner.runtime_ctrl = SimpleNamespace(logAppended=Mock())
            with patch("ui.manual_motion_dialog.writable_embedding_test_root", return_value=Path(tmp)):
                dialog = ManualMotionDialog(owner)
            dialog.timer.stop()
            dialog.motion.connect(dialog.store.axes(True), True)
            drive = alarm_drive(dialog.motion)
            def finish():
                dialog.future.result(timeout=2)
                dialog.tick()
            try:
                dialog.tick()
                finish()
                self.assertEqual(dialog.reset_buttons[0].text(), "清除报警")
                for cancel in (True, False):
                    dialog.reset_buttons[0].click()
                    finish()
                    self.assertIn("电机堵转保护", dialog.alarm_text.text())
                    self.assertFalse(dialog.reset_accept.isEnabled())
                    self.assertTrue(dialog.stop_button.isEnabled())
                    self.assertFalse(dialog.reset_buttons[1].isEnabled())
                    dialog.alarm_confirm.click()
                    drive.opcode.assert_not_called()
                    if cancel:
                        stale = dialog.alarm_review
                        dialog.reset_cancel.click()
                        self.assertIsNone(dialog.alarm_review)
                        with self.assertRaisesRegex(ValueError, "重新确认"):
                            dialog.motion.reset_alarms(stale)
                    else:
                        dialog.reset_accept.click()
                        finish()
                drive.opcode.assert_called_once_with(0xBA)
                self.assertIn("轴1 清除报警完成", dialog.log.toPlainText())
            finally:
                dialog.motion.close_connections()
                dialog.done(0)
                owner.close()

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
            dialog.mode.setCurrentText("离线模拟")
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
            dialog.teach_park_button.click()
            finish()
            self.assertEqual(dialog.store.park_point(True), ((200, 0), False))
            dialog.park_enabled.click()
            self.assertEqual(dialog.store.park_point(True), ((200, 0), True))
            self.assertEqual(dialog.store.park_point(False), (None, False))
            self.assertEqual(dialog.store.points(True), {"cam4": [200, 0]})
            dialog.store.save_park_point([100, -100], True)
            dialog.reload_park()
            self.assertFalse(dialog.park_enabled.isChecked())
            dialog.move_park_button.click()
            finish()
            self.assertEqual(dialog.motion.teach(), [100, -100])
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

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from application.runtime import execution, motion as integration
from application.runtime.capture_plan import build_capture_plan
from application.runtime.controller import RuntimeController
from common.runtime_camera_logging import RuntimeCameraLogService
from devices.m56_servo import STO_ALARM, SimDrive
from services.inspection_runtime import CameraInspectionOutcome
from services.manual_motion import AxisSettings, ManualMotion, MotionSettingsStore


class AutomaticMotionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MotionSettingsStore(Path(self.tmp.name) / "axes.json", Path(self.tmp.name) / "product")
        self.events = []
        self.drives = []
        events = self.events

        class Drive(SimDrive):
            def __init__(drive, host):
                super().__init__(host)
                drive.index = len(self.drives)
                self.drives.append(drive)

            def opcode(drive, code):
                events.append(("opcode", drive.index, code))
                super().opcode(code)

            def brake(drive, release, closed_releases):
                events.append(("brake", drive.index, release))
                super().brake(release, closed_releases)

            def prepare(drive, target, *args):
                events.append(("target", drive.index, target))
                super().prepare(target, *args)

            def close(drive):
                events.append(("close", drive.index))

        self.motion = ManualMotion(drive_factory=Drive)
        self.roles = [f"cam{i}" for i in range(1, 5)]
        self.plan = build_capture_plan({"capture_mode": "flexible", "capture_channels": [
            {"role": role, "physical_role": "cam1", "enabled": True, "stable_delay_ms": 0}
            for role in self.roles
        ]})
        self.runtime = SimpleNamespace(
            _session=SimpleNamespace(product_dir=str(self.store.points_path.parent)),
            _axis_motion=self.motion, _axis_stop_requested=threading.Event(),
            _scheduler=Mock(), _frame_grab_service=Mock(), _light_controller=Mock(),
            _tower_light_controller=Mock(), logAppended=Mock(),
        )
        self.runtime._scheduler.begin_precheck.return_value = SimpleNamespace(allowed=True)
        self.runtime._frame_grab_service.capture_once.side_effect = self.capture
        self.runtime._inspect_frame = Mock(side_effect=self.inspect)
        for target, value in (
            ("application.runtime.motion.settings_for_runtime", self.store),
            ("application.runtime.motion.runtime_capture_plan", self.plan),
            ("application.runtime.execution._precheck_for_capture_channels", (True, "")),
            ("application.runtime.execution._apply_capture_channel_camera_settings", None),
        ):
            patcher = patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def configure(self, mode="simulation", *, timeout=5):
        axes = [AxisSettings(host=f"axis{i}", lower=-1000, upper=1000, timeout=timeout, brake_wait_ms=0)
                for i in range(2)]
        self.store.save_axes(axes, mode == "simulation")
        for index, role in enumerate(self.roles, 1):
            self.store.save_point(role, [index * 100, -index * 100], mode == "simulation")
        self.store.save_automatic_mode(mode)

    def capture(self, role, **kwargs):
        positions = tuple(d.pos for d in self.drives)
        self.events.append(("capture", role, positions))
        self.assertTrue(all(not d.moving for d in self.drives))
        return positions

    def inspect(self, role, frame, **kwargs):
        self.events.append(("inspect", role))
        return CameraInspectionOutcome(role, "OK")

    def run_cycle(self, roles=None):
        handled, result = integration.try_motion_trigger(self.runtime, self.roles if roles is None else roles)
        self.assertTrue(handled)
        return result

    def test_yaml_io_runs_at_each_position_without_reordering_or_skipping_motion(self):
        from application.runtime.workflow import resolve_workflow, cycle_io
        from services.inspection_workflow import generate, save_product
        from devices.io_mapping import IoMapping
        self.configure()
        r = self.runtime
        r._lock_on_ng = False
        r.io_profile = "legacy"
        r._permission_manager = Mock()
        r._io_controller = io = Mock(is_open=True)
        io.mapping = IoMapping.from_json_file(Path(__file__).resolve().parents[1] / "config/defaults/io_mapping.json")
        io.set_output.side_effect = lambda name, value: self.events.append(("output", value))
        order = ["cam1", "cam3", "cam4", "cam2"]
        source = generate(order, axis=True, trigger="foot_switch", require_box=False)
        capture = "      - 按通道方案拍照检测: 当前通道"
        source = source.replace(capture, "      - 输出开启: reserved_out_1\n" + capture
                                + "\n      - 输出关闭: reserved_out_1")
        save_product(self.store.points_path.parent, source, None)
        workflow, roles = resolve_workflow(r, self.roles)
        seq = cycle_io(r, workflow)
        self.assertTrue(seq)
        try:
            handled, outcome = integration.try_motion_trigger(r, roles, workflow=workflow, sequence=seq)
        finally:
            seq.close()
        self.assertTrue(handled)
        self.assertEqual(outcome.final_result, "OK", outcome.error_message)
        expected = []
        for role in order:
            value = int(role[-1]) * 100
            expected.extend([("output", True), ("capture", "cam1", (value, -value)),
                             ("inspect", role), ("output", False)])
        self.assertEqual([e for e in self.events if e[0] in ("capture", "inspect", "output")], expected)

    def prepare_single_cycle(self, alarms=(STO_ALARM, STO_ALARM)):
        from application.runtime.axis_panel import AxisPanel
        from devices.io_mapping import IoMapping
        from services.machine_io import inputs

        self.configure("servo")
        r = self.runtime
        r.io_profile = "axis"
        r._axis_runtime_workspace = True
        r._panelStart = Mock()
        r._reject_pending_ng = lambda: False
        r._reload_runtime_context = Mock()
        r._required_roles = lambda: self.roles
        r._lock_on_ng = False
        r._io_controller = io = Mock(is_open=True)
        mapping = IoMapping.from_json_file(Path(__file__).resolve().parents[1] / "config/defaults/io_mapping_axis.json")
        io.mapping = IoMapping.from_dict(dict(mapping.to_dict(), axis_trigger_mode="start_or_pedal"))
        r._axis_panel = panel = AxisPanel(r, io)
        panel.armed = True
        r.ngBoxSignalChanged = Mock()
        r.motionProgress = Mock()
        r._run_trigger = Mock(side_effect=self.run_cycle)
        r._submit_trigger_task = Mock(return_value=True)
        self.ready_word = (1 << 3) | (1 << 5) | (1 << 6)
        self.clock = 0
        self.alarms = list(alarms)
        self.clear_succeeds = True
        self.on_command = lambda *args: None

        class Drive(self.motion.drive_factory):
            def snapshot(drive):
                return replace(super().snapshot(), al=self.alarms[drive.index % 2])

            def opcode(drive, code):
                super().opcode(code)
                if code == 0xBA and self.clear_succeeds:
                    self.alarms[drive.index % 2] = 0
                self.on_command(drive.index, code)

        self.motion.drive_factory = Drive

        def poll(word):
            self.clock += .07
            io.board.read_di_word.return_value = word
            panel.poll(inputs(io), self.clock)
        self.poll_word = poll
        for target, value in (("settings_for_runtime", self.store), ("runtime_capture_plan", self.plan)):
            patcher = patch("application.runtime.axis_panel." + target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return panel

    def prepare_camera_debug(self):
        from services.camera import HikCameraSettings
        panel = self.prepare_single_cycle()
        r = self.runtime
        r._panel_cycle = r._product_io = None
        r._runner = Mock()
        r._pure_io_selected = lambda: False
        r._runtime_context = SimpleNamespace(inspection_items=[])
        r._frame_grab_service.roles.return_value = ["cam1"]
        r._frame_grab_service.get_device.return_value.settings = HikCameraSettings(exposure_time_us=9000)
        r._build_pending_runtime_result = lambda **kw: SimpleNamespace(
            task_id="debug", product_name="test", recipe_name="")
        for name in ("_sync_camera_settings_store_path", "previewCycleStarted", "previewUpdated",
                     "triggerResultReady", "statusMessageChanged", "_write_runtime_record", "_update_status"):
            setattr(r, name, Mock())
        plan = patch("application.runtime.manual_preview.runtime_capture_plan", return_value=self.plan)
        plan.start()
        self.addCleanup(plan.stop)
        self.poll_word(self.ready_word)
        return panel

    def test_axis_debug_inspects_one_shared_camera_without_motion_or_part_record(self):
        self.prepare_camera_debug()
        r = self.runtime
        RuntimeController.trigger_camera(r, 3)
        run, *args = r._submit_trigger_task.call_args.args
        run(*args)
        self.assertEqual(r._last_runtime_result.final_result, "DEBUG")
        self.assertEqual(r._last_runtime_result.camera_result_map(), {"cam3": "OK"})
        r._frame_grab_service.capture_once.assert_called_once_with("cam1", timeout_ms=1000)
        r._inspect_frame.assert_called_once_with("cam3", (), physical_role="cam1")
        self.assertEqual([c.args for c in r._io_controller.set_camera_light.call_args_list],
                         [(1, True), (1, False)])
        self.assertEqual(r._frame_grab_service.get_device.return_value.apply_settings.call_count, 2)
        self.assertFalse(self.drives)
        self.assertFalse(r._tower_light_controller.mock_calls)
        r._write_runtime_record.assert_not_called()
        r._scheduler.on_completed.assert_not_called()

    def test_axis_debug_rechecks_safety_and_cleans_up_light_on_failure(self):
        panel = self.prepare_camera_debug()
        r = self.runtime
        panel.active = True
        RuntimeController.trigger_camera(r, 1)
        panel.active = False
        r._permission_manager = SimpleNamespace(is_locked=True)
        RuntimeController.trigger_camera(r, 1)
        r._submit_trigger_task.assert_not_called()
        r._permission_manager.is_locked = False
        RuntimeController.trigger_camera(r, 1)
        run, *args = r._submit_trigger_task.call_args.args
        self.poll_word(self.ready_word & ~(1 << 6))
        self.poll_word(self.ready_word)
        run(*args)
        r._io_controller.set_camera_light.assert_not_called()
        r._frame_grab_service.capture_once.assert_not_called()
        RuntimeController.trigger_camera(r, 1)
        run, *args = r._submit_trigger_task.call_args.args
        r._frame_grab_service.capture_once.side_effect = TimeoutError("camera timeout")
        run(*args)
        self.assertIn("camera timeout", r.statusMessageChanged.emit.call_args.args[0])
        r._io_controller.set_camera_light.assert_called_with(1, False)
        self.assertFalse(self.drives)
        r._inspect_frame.assert_not_called()

    def single_request(self, button):
        panel = self.runtime._axis_panel
        for bit in (0, 0, button, button):
            self.poll_word(self.ready_word | bit)
        self.assertIsNotNone(panel.pending)
        self.runtime._submit_trigger_task.reset_mock()
        panel.accept(panel.pending)
        self.runtime._submit_trigger_task.assert_called_once()
        self.runtime._axis_stop_requested.clear()  # RuntimeController clears it on fresh submission.
        return self.runtime._submit_trigger_task.call_args.args[0]

    def test_single_load_pedal_then_green_each_prepare_and_inspect_exactly_one(self):
        panel = self.prepare_single_cycle()
        for i, button in enumerate((1, 4)):
            self.alarms[:] = [STO_ALARM, STO_ALARM]
            self.events.clear()
            self.poll_word(self.ready_word & ~(1 << 6))
            self.poll_word(self.ready_word & ~(1 << 5))
            self.poll_word(self.ready_word)
            self.assertIsNone(panel.pending)
            self.assertEqual(self.events, [])
            job = self.single_request(button)
            job()
            first, second = i * 2, i * 2 + 1
            self.assertEqual(self.events[:6], [
                ("opcode", first, 0xBA), ("opcode", second, 0xBA),
                ("opcode", first, 0x9f), ("opcode", second, 0x9f),
                ("brake", first, True), ("brake", second, True)])
            self.assertEqual([e[1] for e in self.events if e[0] == "inspect"], self.roles)
            self.assertEqual(self.events[-4:], [
                ("brake", first, False), ("brake", second, False), ("close", first), ("close", second)])
            self.assertFalse(self.motion.drives)
            self.assertFalse(panel.active)
            self.assertEqual(self.runtime.motionProgress.emit.call_args.args[0].stage, "complete")
            for _ in range(3):
                self.poll_word(self.ready_word | button)
            self.assertIsNone(panel.pending)
            self.assertEqual(self.runtime._run_trigger.call_count, i + 1)

    def test_single_rejects_non_sto_before_any_reset_or_enable(self):
        self.prepare_single_cycle([STO_ALARM, STO_ALARM | 1])
        self.single_request(1)()
        self.assertFalse([e for e in self.events if e[0] == "opcode" and e[2] in (0xba, 0x9f)])
        self.runtime._run_trigger.assert_not_called()
        self.assertEqual(self.runtime.motionProgress.emit.call_args.args[0].stage, "error")

    def test_overload_on_start_is_translated_and_never_reset(self):
        self.prepare_single_cycle([0x20002000, 0])
        self.single_request(1)()
        self.assertFalse([e for e in self.events if e[0] == "opcode" and e[2] in (0xba, 0x9f, 0x67)])
        detail = self.runtime.motionProgress.emit.call_args.args[0].detail
        self.assertIn("轴1 电机重载保护 + 电机动作异常保护", detail)
        self.assertIn("未发送使能指令", detail)
        self.assertIn("AL=20002000", detail)

    def test_close_logs_last_enable_feedback_without_extra_commands(self):
        self.roles = self.roles[:1]
        self.prepare_single_cycle([0, 0])
        self.single_request(1)()
        log, = [c.args[0] for c in self.runtime.logAppended.emit.call_args_list if "断开通信前采样" in c.args[0]]
        self.assertIn("轴1 无报警 · 已使能", log)
        self.assertIn("位置=100 编码器=100", log)
        self.assertIn("轴2 无报警 · 已使能", log)
        self.assertEqual(self.events[-4:], [("brake", 0, False), ("brake", 1, False), ("close", 0), ("close", 1)])

    def test_combined_alarm_never_auto_resets_on_panel_start(self):
        self.prepare_single_cycle([0x20020000, 0])
        self.single_request(1)()
        self.assertFalse([e for e in self.events if e[0] == "opcode" and e[2] in (0xba, 0x9f, 0x67)])
        self.runtime._run_trigger.assert_not_called()
        self.assertEqual(self.runtime.motionProgress.emit.call_args.args[0].stage, "error")

    def test_single_persistent_sto_prevents_enabling_and_does_not_retry(self):
        self.prepare_single_cycle([0, STO_ALARM])
        self.clear_succeeds = False
        self.single_request(4)()
        self.assertEqual([e for e in self.events if e[0] == "opcode" and e[2] != 0xe2],
                         [("opcode", 1, 0xBA)])
        self.runtime._run_trigger.assert_not_called()
        self.assertNotIn(("brake", 0, True), self.events)
        trace, = [call.args[0] for call in self.runtime.logAppended.emit.call_args_list
                  if call.args[0].startswith("[axis-start]")]
        self.assertRegex(trace, r"轴2清警后 [^ ]+ 轴2 AL=00020000")
        self.assertIn("使能前复核", trace)
        self.assertNotIn("轴1使能前", trace)
        self.assertIn("轴2 AL=00020000", self.runtime.motionProgress.emit.call_args.args[0].detail)

    def test_single_sto_then_delayed_enable_waits_for_each_axis_without_replaying(self):
        self.roles = self.roles[:1]
        self.prepare_single_cycle()
        remaining = [2, 1]

        class SlowDrive(self.motion.drive_factory):
            def snapshot(drive):
                sample = super().snapshot()
                if sample.al:
                    return replace(sample, sc=0x00060004)
                if drive.enabled and remaining[drive.index]:
                    remaining[drive.index] -= 1
                    return replace(sample, sc=0x00068000)
                return replace(sample, sc=sample.sc | 0x60000 if drive.enabled else 0x00068000)

        self.motion.drive_factory = SlowDrive
        self.single_request(1)()
        self.assertEqual(remaining, [0, 0])
        stages = [c.args[0].stage for c in self.runtime.motionProgress.emit.call_args_list]
        self.assertEqual(stages[:6], ["connecting", "preparing", "enabling_1", "enabling_2",
                                     "enabled", "axes_ready"])
        self.assertEqual(stages[-1], "complete")
        self.assertEqual(self.events[:6], [
            ("opcode", 0, 0xBA), ("opcode", 1, 0xBA),
            ("opcode", 0, 0x9f), ("opcode", 1, 0x9f),
            ("brake", 0, True), ("brake", 1, True)])
        self.assertEqual(self.runtime._frame_grab_service.capture_once.call_count, 1)
        trace, = [c.args[0] for c in self.runtime.logAppended.emit.call_args_list
                  if c.args[0].startswith("[axis-start]")]
        self.assertRegex(trace, r"轴1使能后 [^|]+SC=00068000 使能=0")
        self.assertRegex(trace, r"轴1使能末次反馈 [^|]+SC=00068009 使能=1")
        self.assertRegex(trace, r"轴1使能指令 发出=\S+ 确认=\S+ 耗时=[\d.]+ms 读回次数=3")
        self.assertRegex(trace, r"轴2使能指令 发出=\S+ 确认=\S+ 耗时=[\d.]+ms 读回次数=2")

    def test_default_log_captures_enable_timeout_after_cleared_sto(self):
        self.prepare_single_cycle([0, STO_ALARM])
        log = RuntimeCameraLogService(Path(self.tmp.name) / "runtime_camera.log")
        self.runtime.logAppended.emit.side_effect = log.record

        class LagDrive(self.motion.drive_factory):
            def snapshot(drive):
                sample = super().snapshot()
                if drive.index == 1 and drive.enabled:
                    return replace(sample, sc=sample.sc & ~1)
                return sample

        self.motion.drive_factory = LagDrive
        try:
            self.poll_word(self.ready_word & ~(1 << 6))
            self.poll_word(self.ready_word)
            self.single_request(4)()
        finally:
            log.shutdown()
        lines = log.path.read_text(encoding="utf-8").splitlines()
        inputs = [line for line in lines if "[双轴] 输入采样" in line]
        self.assertEqual(len(inputs), 2)
        self.assertIn("curtain_clear=0", inputs[0])
        self.assertIn("safety_ok=1 curtain_clear=1 machine_off=0", inputs[1])
        trace, = [line for line in lines if "[axis-start]" in line]
        self.assertIn("产品=product 模式=servo", trace)
        self.assertRegex(trace, r"启动初检 [^|]+轴2 AL=00020000")
        self.assertRegex(trace, r"轴2清警后 \+\d+\.\dms 轴2 AL=00000000")
        self.assertRegex(trace, r"轴2使能后 [^|]+轴2 AL=00000000 SC=00008008 使能=0")
        self.assertRegex(trace, r"轴2使能指令 发出=\S+ 中止=\S+ 耗时=[\d.]+ms 读回次数=\d+")
        message = "轴2使能确认超时，限时 500 ms，轴2 AL=00000000 SC=00008008 使能=0 ServoReady=1 故障位=0"
        self.assertIn(message, self.runtime.motionProgress.emit.call_args.args[0].detail)
        self.assertTrue(any("[双轴] 运行中止：" + message in line for line in lines))
        self.assertEqual([e for e in self.events if e[0] == "opcode" and e[2] != 0xe2],
                         [("opcode", 1, 0xBA), ("opcode", 0, 0x9f), ("opcode", 1, 0x9f)])
        self.assertFalse(any(e[0] == "brake" and e[2] for e in self.events))
        self.assertFalse(any(e[0] in ("target", "capture") for e in self.events))
        self.assertFalse(self.motion.drives)

    def test_enable_pending_latches_curtain_drop_even_if_it_recovers(self):
        self.prepare_single_cycle([0, 0])
        def interrupt(wait):
            self.poll_word(self.ready_word & ~(1 << 6))
            self.poll_word(self.ready_word)
            return True
        self.on_command = lambda index, code: setattr(self.drives[index], "enabled", False)
        with patch.object(self.motion.cancel, "wait", side_effect=interrupt) as waited:
            self.single_request(4)()
        waited.assert_called_once()
        status = self.runtime.motionProgress.emit.call_args.args[0]
        self.assertEqual(status.stage, "error")
        self.assertIn("光栅未就绪", status.detail)
        self.assertEqual([e for e in self.events if e[0] == "opcode" and e[2] != 0xe2],
                         [("opcode", 0, 0x9f)])
        self.assertFalse(any(e[0] == "brake" and e[2] for e in self.events))
        self.assertFalse(self.motion.drives)
        self.runtime._run_trigger.assert_not_called()

    def test_new_alarm_on_other_axis_while_enable_pending_aborts_without_reset(self):
        self.prepare_single_cycle([0, 0])
        def interrupt(wait):
            self.alarms[1] = STO_ALARM
            return False
        self.on_command = lambda index, code: setattr(self.drives[index], "enabled", False)
        with patch.object(self.motion.cancel, "wait", side_effect=interrupt) as waited:
            self.single_request(1)()
        waited.assert_called_once()
        status = self.runtime.motionProgress.emit.call_args.args[0]
        self.assertEqual(status.stage, "error")
        self.assertIn("轴2 存在 STO 报警", status.detail)
        self.assertEqual([e for e in self.events if e[0] == "opcode" and e[2] != 0xe2],
                         [("opcode", 0, 0x9f)])
        self.assertFalse(any(e[0] == "brake" and e[2] for e in self.events))
        self.runtime._run_trigger.assert_not_called()

    def test_diagnostics_failure_does_not_mask_drive_error(self):
        self.prepare_single_cycle([0x20020000, 0])

        def broken_log(line):
            if line.startswith(("[双轴] 输入采样", "[axis-start]")):
                raise IOError("diagnostic sink unavailable")

        self.runtime.logAppended.emit.side_effect = broken_log
        self.single_request(4)()
        status = self.runtime.motionProgress.emit.call_args.args[0]
        self.assertEqual(status.stage, "error")
        self.assertIn("轴1 STO", status.detail)
        self.assertIn("AL=20020000", status.detail)
        self.assertFalse(self.motion.drives)
        self.runtime._run_trigger.assert_not_called()

    def test_single_rechecks_inputs_before_work_even_if_poller_has_not_seen_loss(self):
        self.prepare_single_cycle()
        for lost in (3, 5, 6):
            job = self.single_request(4)
            self.runtime._io_controller.board.read_di_word.return_value &= ~(1 << lost)
            job()
            self.assertEqual(self.events, [])
            self.assertFalse(self.runtime._axis_panel.active)
        self.runtime._run_trigger.assert_not_called()

    def test_single_curtain_drop_during_reset_prevents_enable_even_if_restored(self):
        self.prepare_single_cycle()
        def interrupt(index, code):
            if index == 0 and code == 0xba:
                self.poll_word(self.ready_word & ~(1 << 6))
                self.poll_word(self.ready_word)
        self.on_command = interrupt
        self.single_request(1)()
        self.assertEqual([e for e in self.events if e[0] == "opcode" and e[2] != 0xe2],
                         [("opcode", 0, 0xba)])
        self.runtime._run_trigger.assert_not_called()
        self.assertFalse(self.motion.drives)

    def test_single_lost_enable_on_partner_prevents_both_brake_releases(self):
        self.prepare_single_cycle([0, 0])
        def disable_first(index, code):
            if index == 1 and code == 0x9f:
                self.drives[0].enabled = False
        self.on_command = disable_first
        self.single_request(1)()
        self.assertIn(("opcode", 1, 0x9f), self.events)
        self.assertFalse(any(e[0] == "brake" and e[2] for e in self.events))
        self.assertFalse(any(e[0] == "opcode" and e[2] == 0xba for e in self.events))
        self.runtime._run_trigger.assert_not_called()

    def test_single_interruption_during_move_is_not_treated_as_normal_loading(self):
        self.prepare_single_cycle([0, 0])
        def trip(index, code):
            if index == 0 and code == 0x67:
                self.poll_word(self.ready_word & ~(1 << 6))
                self.poll_word(self.ready_word)
        self.on_command = trip
        self.single_request(4)()
        self.assertTrue(self.motion.fault)
        self.assertEqual(self.runtime.motionProgress.emit.call_args.args[0].stage, "error")
        self.assertFalse(any(e[0] == "inspect" for e in self.events))
        self.events.clear()
        self.alarms[:] = [STO_ALARM, STO_ALARM]
        self.single_request(1)()
        self.assertEqual(self.events, [])
        self.assertTrue(self.motion.fault)
        self.assertEqual(self.runtime.motionProgress.emit.call_args.args[0].stage, "error")

    def test_single_losing_feedback_before_brake_never_releases(self):
        self.prepare_single_cycle([0, 0])
        def interrupt(index, code):
            if index == 1 and code == 0x9f:
                self.runtime._io_controller.board.read_di_word.return_value &= ~(1 << 5)
        self.on_command = interrupt
        self.single_request(4)()
        self.assertFalse(any(e[0] == "brake" and e[2] for e in self.events))
        self.runtime._run_trigger.assert_not_called()
        self.assertEqual(self.runtime.motionProgress.emit.call_args.args[0].stage, "error")

    def test_single_cannot_replay_after_workspace_exit_or_io_failure(self):
        panel = self.prepare_single_cycle()
        job = self.single_request(1)
        RuntimeController.set_axis_runtime_workspace(self.runtime, False)
        RuntimeController.set_axis_runtime_workspace(self.runtime, True)
        job()
        self.assertEqual(self.events, [])
        job = self.single_request(4)
        self.runtime._io_controller.board.read_di_word.side_effect = OSError("board offline")
        job()
        self.assertFalse(panel.active)
        self.assertEqual(self.events, [])
        self.runtime._run_trigger.assert_not_called()

    def test_panel_stop_during_first_view_finishes_the_part_then_brakes(self):
        from application.runtime.axis_panel import AxisPanel
        from devices.io_mapping import IoMapping
        self.configure("servo")
        r = self.runtime
        r.io_profile = "axis"
        r._reject_pending_ng = lambda: False
        r._reload_runtime_context = Mock()
        r._required_roles = lambda: self.roles
        r._lock_on_ng = False
        r._io_controller = io = Mock(is_open=True)
        io.mapping = IoMapping.from_json_file(Path(__file__).resolve().parents[1] / "config/defaults/io_mapping_axis.json")
        io.board.read_di_word.return_value = (1 << 3) | (1 << 5) | (1 << 6)
        r._axis_panel = panel = AxisPanel(r, io)
        values = dict(machine_on=False, machine_off=False, curtain_clear=True,
                      safety_ok=True, foot_switch=False)
        panel.poll(values, 0)
        panel.poll(values, 1)
        panel.active = True

        def press_when_ready(event):
            if event.stage == "waiting" and not panel.draining:
                panel.poll(dict(values, foot_switch=True), 1.1)
                panel.poll(dict(values, foot_switch=True), 1.16)
                panel.poll(values, 1.2)

        r.motionProgress = Mock()
        r.motionProgress.emit.side_effect = press_when_ready
        def inspect(role, frame, **kwargs):
            if role == "cam1":
                panel.poll(dict(values, machine_off=True), 2)
            return self.inspect(role, frame, **kwargs)
        r._inspect_frame.side_effect = inspect
        r._run_trigger = lambda: self.run_cycle()
        with patch("application.runtime.axis_panel.settings_for_runtime", return_value=self.store), \
                patch("application.runtime.axis_panel.runtime_capture_plan", return_value=self.plan), \
                patch("application.runtime.axis_panel.time") as panel_clock:
            panel_clock.sleep.side_effect = AssertionError("Pedal press did not start the inspection")
            panel.run()
        self.assertEqual([e[1] for e in self.events if e[0] == "inspect"], self.roles)
        self.assertEqual([e[2] for e in self.events if e[0] == "capture"],
                         [(100, -100), (200, -200), (300, -300), (400, -400)])
        self.assertTrue(panel.draining)
        self.assertTrue(all(("brake", i, False) in self.events for i in range(2)))
        self.assertFalse(self.motion.drives)
        self.assertFalse(panel.running)
        self.assertFalse(panel.active)
        r._tower_light_controller.show_ok.assert_called_once()
        self.assertTrue(all(c.args == (1,) for c in r._light_controller.prepare_capture.call_args_list))

    def test_old_product_never_creates_or_connects_axes(self):
        del self.runtime._axis_motion
        with patch.object(integration, "motion_for_runtime") as factory:
            self.assertEqual(integration.try_motion_trigger(self.runtime, self.roles), (False, None))
            factory.assert_not_called()
        self.assertEqual(self.events, [])

    def test_disabled_product_ignores_past_axis_fault_after_safe_disconnect(self):
        self.motion.fault = "previous simulated timeout"
        self.assertEqual(integration.try_motion_trigger(self.runtime, self.roles), (False, None))
        self.assertEqual(self.events, [])

    def test_disabled_mode_preserves_both_legacy_dispatches_and_debug(self):
        runtime = self.runtime
        runtime._reject_pending_ng = lambda: False
        runtime._sync_camera_settings_store_path = Mock()
        runtime._reload_runtime_context = Mock()
        runtime._runner = Mock()
        runtime._permission_manager = None
        runtime._build_pending_runtime_result = lambda **_: SimpleNamespace(task_id="test")
        runtime.previewCycleStarted = Mock()
        runtime.previewUpdated = Mock()
        runtime._update_status = Mock()
        runtime._required_roles = lambda: self.roles
        runtime._run_single_multi_light_trigger = Mock()
        runtime._precheck_for_roles = Mock()
        runtime._finalize_trigger_outcome = Mock()
        with patch("application.runtime.controller.is_single_multi_light_mode", return_value=False):
            RuntimeController._run_trigger(runtime)
            runtime._runner.on_roles_trigger.assert_called_once_with(self.roles)
            RuntimeController._run_trigger_camera(runtime, 4)
            runtime._runner.on_single_camera_debug_trigger.assert_called_once_with(4)
        with patch("application.runtime.controller.is_single_multi_light_mode", return_value=True):
            RuntimeController._run_trigger(runtime)
            runtime._run_single_multi_light_trigger.assert_called_with(self.roles)
            RuntimeController._run_trigger_camera(runtime, 4)
            runtime._run_single_multi_light_trigger.assert_called_with(["cam4"])
        self.assertEqual(self.events, [])

    def test_four_points_capture_same_camera_after_arrival_and_aggregate_and(self):
        self.configure()
        progress = []
        self.runtime.motionProgress = SimpleNamespace(emit=progress.append)
        from services.inspection_scheduler import InspectionScheduler
        from services.permission_manager import PermissionManager
        from services.run_state import RunStateMachine, RunState
        self.runtime._scheduler = InspectionScheduler(RunStateMachine(), PermissionManager("test"))
        def inspect(role, frame, **kwargs):
            self.inspect(role, frame, **kwargs)
            return CameraInspectionOutcome(role, "NG" if role == "cam2" else "OK")
        self.runtime._inspect_frame.side_effect = inspect
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.assertEqual(self.runtime._scheduler.state, RunState.LockedByNg)
        self.assertEqual(list(result.camera_outcomes), self.roles)
        self.assertEqual(progress[-1].stage, "complete")
        for role in self.roles:
            events = [event for event in progress if event.role == role]
            stages = [event.stage for event in events]
            self.assertLess(stages.index("moving"), stages.index("arrived"))
            self.assertLess(stages.index("arrived"), stages.index("capturing"))
            self.assertLess(stages.index("capturing"), stages.index("inspecting"))
            arrival = events[stages.index("arrived")]
            self.assertEqual(arrival.positions, arrival.targets)
        self.assertEqual([e for e in self.events if e[0] == "capture"], [
            ("capture", "cam1", (i * 100, -i * 100)) for i in range(1, 5)
        ])
        self.assertLess(self.events.index(("opcode", 1, 0x9f)), self.events.index(("brake", 0, True)))
        for i in range(1, 4):
            self.assertLess(self.events.index(("inspect", f"cam{i}")),
                            self.events.index(("target", 0, (i + 1) * 100)))
        self.assertEqual(self.events[-4:], [("brake", 0, False), ("brake", 1, False), ("close", 0), ("close", 1)])
        self.assertFalse(self.motion.drives)

    def _signal_second_move(self):
        second_move = threading.Event()
        drive_class = self.motion.drive_factory
        opcode = drive_class.opcode
        def signal(drive, code):
            opcode(drive, code)
            if code == 0x67 and drive.index == 1 and drive.fp_count == 2:
                second_move.set()
        drive_class.opcode = signal
        return second_move

    def test_next_move_overlaps_previous_inspection_but_next_photo_waits(self):
        self.configure()
        second_move = self._signal_second_move()
        first_done = threading.Event()
        def inspect(role, frame, **kwargs):
            if role == "cam1":
                self.assertTrue(second_move.wait(2), "still waiting for inspection before moving")
                self.assertEqual(frame, (100, -100))
                first_done.set()
                return CameraInspectionOutcome(role, "NG")
            self.assertEqual(frame, (200, -200))
            return self.inspect(role, frame, **kwargs)
        def capture(role, **kwargs):
            if second_move.is_set():
                self.assertTrue(first_done.is_set())
            return self.capture(role, **kwargs)
        self.runtime._inspect_frame.side_effect = inspect
        self.runtime._frame_grab_service.capture_once.side_effect = capture
        result = self.run_cycle(self.roles[:2])
        self.assertEqual((result.final_result, result.error_message), ("NG", ""))
        self.assertEqual([(k, v.result) for k, v in result.camera_outcomes.items()],
                         [("cam1", "NG"), ("cam2", "OK")])

    def test_worker_fault_during_move_aborts_without_second_photo_or_park(self):
        self.configure()
        self.store.save_park_point([450, -550], True)
        self.store.enable_park(True, True)
        second_move = self._signal_second_move()
        def inspect(*args, **kwargs):
            self.assertTrue(second_move.wait(2))
            raise RuntimeError("inference session failed")
        self.runtime._inspect_frame.side_effect = inspect
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.assertIn("inference session failed", result.error_message)
        self.assertTrue(self.motion.cancel.is_set())
        self.assertEqual([d.fp_count for d in self.drives], [2, 2])
        self.runtime._frame_grab_service.capture_once.assert_called_once()
        self.assertFalse(self.motion.drives)
        self.assertTrue(all(("brake", i, False) in self.events for i in range(2)))
        self.runtime._scheduler.on_completed.assert_not_called()

    def test_motion_error_brakes_before_waiting_for_worker_and_drains_before_return(self):
        self.configure()
        closed = threading.Event()
        worker_done = threading.Event()
        drive_class = self.motion.drive_factory
        original_close = drive_class.close
        def close(drive):
            original_close(drive)
            if drive.index == 1:
                closed.set()
        drive_class.close = close
        def capture(role, **kwargs):
            frame = self.capture(role, **kwargs)
            self.drives[0].lose_fp_reply = True
            return frame
        def inspect(role, frame, **kwargs):
            self.assertTrue(closed.wait(2), "cleanup waited for inspection before stopping")
            worker_done.set()
            return self.inspect(role, frame, **kwargs)
        self.runtime._frame_grab_service.capture_once.side_effect = capture
        self.runtime._inspect_frame.side_effect = inspect
        result = self.run_cycle()
        self.assertIn("FP响应丢失", result.error_message)
        self.assertTrue(worker_done.is_set())
        self.assertEqual(list(result.camera_outcomes), ["cam1"])
        self.assertEqual([d.fp_count for d in self.drives], [2, 1])

    def test_product_yaml_moves_and_captures_in_reverse_order_on_shared_camera(self):
        from application.runtime.workflow import resolve_workflow
        from services.inspection_workflow import generate, save_product
        from services.inspection_scheduler import InspectionScheduler
        from services.permission_manager import PermissionManager
        from services.run_state import RunStateMachine

        self.configure()
        self.runtime.io_profile = "legacy"
        self.runtime._scheduler = InspectionScheduler(RunStateMachine(), PermissionManager("test"))
        source = generate(["cam2", "cam1"], axis=True, trigger="foot_switch", require_box=False)
        save_product(self.store.points_path.parent, source, None)
        with patch("application.runtime.workflow.settings_for_runtime", return_value=self.store):
            workflow, roles = resolve_workflow(self.runtime, ["cam1", "cam2"])
        handled, outcome = integration.try_motion_trigger(self.runtime, roles, workflow=workflow)
        self.assertTrue(handled)
        self.assertEqual(outcome.final_result, "OK")
        self.assertEqual(list(outcome.camera_outcomes), ["cam2", "cam1"])
        self.assertEqual([e for e in self.events if e[0] == "capture"],
                         [("capture", "cam1", (200, -200)), ("capture", "cam1", (100, -100))])
        self.runtime._tower_light_controller.show_ok.assert_called_once_with(flash_ms=500)
        self.assertFalse(self.motion.drives)

    def test_three_inspections_then_park_before_ng_and_no_extra_capture(self):
        self.configure()
        self.store.save_park_point([-700, 800], True)
        self.store.enable_park(True, True)
        progress = []
        self.runtime.motionProgress = SimpleNamespace(emit=progress.append)
        def inspect(role, frame, **kwargs):
            self.inspect(role, frame, **kwargs)
            return CameraInspectionOutcome(role, "NG" if role == "cam2" else "OK")
        self.runtime._inspect_frame.side_effect = inspect
        self.runtime._scheduler.on_completed.side_effect = lambda **kwargs: self.events.append(("result",))
        result = self.run_cycle(self.roles[:3])
        self.assertEqual((result.final_result, result.error_message), ("NG", ""))
        self.assertEqual(list(result.camera_outcomes), self.roles[:3])
        self.assertEqual(self.runtime._frame_grab_service.capture_once.call_count, 3)
        self.assertLess(self.events.index(("inspect", "cam3")), self.events.index(("target", 0, -700)))
        self.assertLess(self.events.index(("target", 1, 800)), self.events.index(("result",)))
        self.assertEqual(progress[-1].positions, (-700, 800))
        self.assertEqual(progress[-1].order, tuple(self.roles[:3]))
        self.assertIn("parked", [s.stage for s in progress])

    def _run_yaml_park(self, *, miss=False, interrupt=False, interrupt_at_hold=False):
        import numpy as np
        from application.inspection_executor import InspectionExecutionResponse
        from common.localization_methods import TemplateMatchMiss
        from domain import InspectionItem
        from services.inspection_scheduler import InspectionScheduler
        from services.inspection_workflow import generate, save_product
        from services.permission_manager import PermissionManager
        from services.run_state import RunStateMachine

        self.roles = ["cam1", "cam2"]
        self.prepare_single_cycle([0, 0])
        self.store.save_park_point([450, -550], False)
        self.store.enable_park(True, False)
        source = generate(self.roles, axis=True, trigger="start_or_pedal", require_box=True)
        source = source.replace("      - 等待定位完成", "      - 等待定位完成\n      - 延时: 1")
        save_product(self.store.points_path.parent, source, None)
        r = self.runtime
        r._session.current_product = "sample"
        r._lock_on_ng = True
        r._permission_manager = PermissionManager("test")
        r._scheduler = InspectionScheduler(RunStateMachine(), r._permission_manager)
        r._runner = Mock()
        r._runtime_context = SimpleNamespace(
            inspection_items=[InspectionItem("roi1", role, role, "roi1") for role in self.roles])
        r._record_service = None
        r._capture_retention_policy = "ng_only"
        r._frame_lock, r._inspect_lock = threading.Lock(), threading.Lock()
        for name in ("_sync_camera_settings_store_path", "_build_pending_runtime_result", "_update_status",
                     "previewCycleStarted", "previewUpdated", "recordPathChanged", "triggerResultReady",
                     "_write_runtime_record", "_submit_persistence_task", "_write_release_log"):
            setattr(r, name, Mock())
        r._inspection_executor = Mock()
        def inspect(request):
            self.assertFalse(r._permission_manager.is_locked)
            if miss and request.camera_id == "cam1":
                raise TemplateMatchMiss("match failure")
            return InspectionExecutionResponse(request.camera_id, "OK")
        r._inspection_executor.execute.side_effect = inspect
        r._inspect_frame = lambda *a, **kw: execution._inspect_frame(r, *a, **kw)
        r._finalize_trigger_outcome = lambda *a, **kw: execution._finalize_trigger_outcome(r, *a, **kw)
        r._run_trigger = lambda: RuntimeController._run_trigger(r)
        r.triggerResultReady.emit.side_effect = lambda result, _: self.events.append(("result", result))
        r._tower_light_controller.show_ok.side_effect = lambda **kw: self.events.append(("green",))
        def during_move(index, code):
            if code == 0x67 and index == 1 and r._panel_cycle.returning:
                self.events.append(("parking",))
                if interrupt:
                    self.poll_word(self.ready_word & ~(1 << 6))
                    self.poll_word(self.ready_word)
        self.on_command = during_move
        if interrupt_at_hold:
            drive_class = self.motion.drive_factory
            original_brake = drive_class.brake
            def hold(drive, release, polarity):
                original_brake(drive, release, polarity)
                if not release and drive.index == 1:
                    self.poll_word(self.ready_word & ~(1 << 6))
                    self.poll_word(self.ready_word)
            drive_class.brake = hold
        with patch("application.runtime.workflow.settings_for_runtime", return_value=self.store), \
             patch("application.runtime.controller.frame_to_bgr_image", return_value=np.zeros((16, 16, 3), np.uint8)):
            self.single_request(1)()
        return r

    def test_single_yaml_template_miss_keeps_both_images_and_locks_after_park(self):
        from services.run_state import RunState
        r = self._run_yaml_park(miss=True)
        last = r.motionProgress.emit.call_args.args[0]
        self.assertEqual((last.stage, last.role, last.positions), ("complete", "park", (450, -550)), last.detail)
        self.assertEqual([e[2] for e in self.events if e[0] == "capture"], [(100, -100), (200, -200)])
        self.assertEqual(r._scheduler.state, RunState.LockedByNg)
        r._tower_light_controller.show_ng.assert_called_once()
        r._tower_light_controller.show_ok.assert_not_called()
        r._write_runtime_record.assert_called_once()
        record = r._write_runtime_record.call_args.args[0]
        self.assertEqual((record.final_result, record.error_message, record.is_system_error), ("NG", "", False))
        self.assertEqual([(i.camera_id, i.result) for i in record.item_results], [("cam1", "NG"), ("cam2", "OK")])
        self.assertIn("match failure", record.item_results[0].detail)
        self.assertNotIn("match failure", record.item_results[1].detail)
        self.assertEqual(set(r._submit_persistence_task.call_args.kwargs["preview_frames"]), set(self.roles))

    def test_park_verified_before_display_green_and_record(self):
        r = self._run_yaml_park()
        r.triggerResultReady.emit.assert_called_once()
        r._write_runtime_record.assert_called_once()
        self.assertEqual(r._write_runtime_record.call_args.args[0].final_result, "OK")
        self.assertLess(self.events.index(("parking",)), self.events.index(("brake", 1, False)))
        for event in (("result", "OK"), ("green",)):
            self.assertLess(self.events.index(("close", 1)), self.events.index(event))
        self.assertFalse(self.motion.drives)

    def _assert_interrupted_park(self, r):
        self.assertIn(("parking",), self.events)
        r.triggerResultReady.emit.assert_called_once()
        self.assertEqual(r.triggerResultReady.emit.call_args.args[0], "INTERRUPTED")
        self.assertNotIn("OK", r.triggerResultReady.emit.call_args.args[1])
        r._write_runtime_record.assert_called_once()
        record = r._write_runtime_record.call_args.args[0]
        self.assertEqual(record.final_result, "INTERRUPTED")
        self.assertEqual(record.camera_result_map(), {"cam1": "OK", "cam2": "OK"})
        self.assertTrue(record.is_system_error)
        self.assertIn("光栅", record.error_message)
        self.assertFalse(r._permission_manager.is_locked)
        self.assertTrue(self.motion.fault)
        self.assertFalse(self.motion.drives)
        self.assertEqual(self.events.count(("target", 1, -550)), 1)
        r._tower_light_controller.show_ok.assert_not_called()
        r._tower_light_controller.show_ng.assert_not_called()
        r._tower_light_controller.all_off.assert_called_once()
        self.assertNotIn(("result", "OK"), self.events)
        self.assertEqual(r._write_release_log.call_args.kwargs["event_type"], "park_interrupted")
        # Raw images remain available. No second pass with result overlays.
        previews = r.previewUpdated.emit.call_args_list
        self.assertEqual([c.args[0] for c in previews], self.roles)
        for call in previews:
            self.assertFalse(call.args[1].roi_shapes or call.args[1].measurements)
            self.assertIsNot(call.args[1], r._last_preview_frames[call.args[0]])

    def test_curtain_pulse_during_park_neither_passes_nor_locks_good_piece(self):
        self._assert_interrupted_park(self._run_yaml_park(interrupt=True))

    def test_curtain_lost_at_target_before_final_stop_cannot_publish_ok(self):
        r = self._run_yaml_park(interrupt_at_hold=True)
        self.assertEqual([d.pos for d in self.drives], [450, -550])
        self._assert_interrupted_park(r)

    def test_curtain_during_park_preserves_real_ng_interlock(self):
        r = self._run_yaml_park(miss=True, interrupt=True)
        self.assertTrue(r._permission_manager.is_locked)
        self.assertEqual(r._write_runtime_record.call_args.args[0].final_result, "NG")
        self.assertEqual(r.triggerResultReady.emit.call_args.args[0], "NG")
        self.assertTrue(self.motion.fault)
        r._tower_light_controller.show_ok.assert_not_called()

    def test_original_cycle_continues_after_shape_and_ncc_misses_without_park(self):
        self.configure()
        self.runtime._inspect_frame.side_effect = [
            RuntimeError("match failure"), RuntimeError("NCC did not find any match."),
            CameraInspectionOutcome("cam3", "OK"),
        ]
        result = self.run_cycle(self.roles[:3])
        self.assertEqual((result.final_result, result.error_message), ("NG", ""))
        self.assertEqual([o.result for o in result.camera_outcomes.values()], ["NG", "NG", "OK"])
        self.assertEqual([d.fp_count for d in self.drives], [3, 3])
        self.runtime._scheduler.on_completed.assert_called_once_with(final_ok=False)
        self.runtime._scheduler.on_error.assert_not_called()

    def test_camera_error_with_match_text_still_aborts(self):
        self.configure()
        self.runtime._frame_grab_service.capture_once.side_effect = RuntimeError("match failure")
        result = self.run_cycle(self.roles[:2])
        self.assertEqual((result.camera_outcomes, result.error_message), ({}, "match failure"))
        self.assertEqual([d.fp_count for d in self.drives], [1, 1])

    def test_inspection_fault_with_similar_text_aborts(self):
        self.configure()
        self.runtime._inspect_frame.side_effect = RuntimeError("match failure: model not loaded")
        result = self.run_cycle(self.roles[:2])
        self.assertIn("model not loaded", result.error_message)
        self.assertEqual([d.fp_count for d in self.drives], [1, 1])

    def test_stop_at_template_miss_prevents_next_move_or_park(self):
        self.configure()
        self.store.save_park_point([450, -550], True)
        self.store.enable_park(True, True)
        def inspect(*args, **kwargs):
            integration.request_motion_stop(self.runtime)
            raise RuntimeError("match failure")
        self.runtime._inspect_frame.side_effect = inspect
        result = self.run_cycle(self.roles[:2])
        self.assertIn("中止", result.error_message)
        self.assertEqual([d.fp_count for d in self.drives], [1, 1])
        self.runtime._scheduler.on_completed.assert_not_called()

    def test_reused_panel_cycle_parks_after_each_product(self):
        self.configure()
        self.store.save_park_point([500, 600], True)
        self.store.enable_park(True, True)
        roles = self.roles[:3]
        cycle = self.runtime._panel_cycle = integration._new_cycle(self.runtime, self.store, "simulation", roles)
        self.addCleanup(cycle.finish)
        cycle.start()
        for _ in range(2):
            result = self.run_cycle(roles)
            self.assertEqual((result.final_result, result.error_message), ("OK", ""))
            self.assertEqual(tuple(d.pos for d in self.drives), (500, 600))
            self.assertTrue(cycle.started)
        self.assertEqual(self.runtime._frame_grab_service.capture_once.call_count, 6)
        self.assertEqual([e[2] for e in self.events if e[:2] == ("target", 0)], [100, 200, 300, 500] * 2)

    def test_single_cycle_parks_before_brake_and_completion(self):
        self.roles = self.roles[:1]
        self.prepare_single_cycle([0, 0])
        self.store.save_park_point([450, -550], False)
        self.store.enable_park(True, False)
        self.single_request(1)()
        self.assertLess(self.events.index(("target", 1, -550)), self.events.index(("brake", 0, False)))
        final = self.runtime.motionProgress.emit.call_args.args[0]
        self.assertEqual((final.stage, final.positions, final.role), ("complete", (450, -550), "park"))
        self.runtime._frame_grab_service.capture_once.assert_called_once()

    def test_panel_stop_on_last_frame_prevents_new_park_move(self):
        self.roles = self.roles[:1]
        panel = self.prepare_single_cycle([0, 0])
        self.store.save_park_point([450, -550], False)
        self.store.enable_park(True, False)
        def stop(*args, **kwargs):
            panel.draining = True
            return self.inspect(*args, **kwargs)
        self.runtime._inspect_frame.side_effect = stop
        self.single_request(1)()
        self.assertNotIn(("target", 0, 450), self.events)
        self.runtime._tower_light_controller.show_ok.assert_not_called()
        self.assertEqual(self.runtime.motionProgress.emit.call_args.args[0].stage, "error")

    def test_safety_loss_while_returning_aborts_without_replaying_motion(self):
        self.roles = self.roles[:1]
        self.prepare_single_cycle([0, 0])
        self.store.save_park_point([450, -550], False)
        self.store.enable_park(True, False)
        def drop_safety(index, code):
            if index == 1 and code == 0x67 and self.runtime._panel_cycle.returning:
                self.poll_word(self.ready_word & ~(1 << 6))
        self.on_command = drop_safety
        self.single_request(1)()
        self.assertEqual(self.events.count(("target", 1, -550)), 1)
        self.assertFalse(self.motion.drives)
        self.runtime._tower_light_controller.show_ok.assert_not_called()
        self.runtime._scheduler.on_completed.assert_not_called()
        self.assertEqual(self.runtime.motionProgress.emit.call_args.args[0].stage, "error")

    def test_park_failure_never_publishes_ok_or_retries(self):
        self.configure()
        self.store.save_park_point([-700, 800], True)
        self.store.enable_park(True, True)
        def inspect(*args, **kwargs):
            self.drives[0].lose_fp_reply = True
            return self.inspect(*args, **kwargs)
        self.runtime._inspect_frame.side_effect = inspect
        result = self.run_cycle(["cam1"])
        self.assertTrue(result.error_message)
        self.assertEqual(result.final_result, "NG")
        self.assertEqual(self.events.count(("target", 0, -700)), 1)
        self.runtime._tower_light_controller.show_ok.assert_not_called()
        self.assertFalse(self.motion.drives)

    def test_invalid_park_rejected_before_connect(self):
        from common.safe_io import atomic_write_json
        self.configure()
        data = self.store.read_strict(self.store.points_path)
        for pair in ([1, 1001], [False, 50], [], None):
            data["simulation_park"] = {"enabled": True, "positions": pair}
            atomic_write_json(self.store.points_path, data)
            with self.assertRaises(ValueError):
                self.run_cycle()
            self.assertEqual(self.events, [])

    def test_single_channel_debug_uses_only_selected_point(self):
        self.configure()
        result = self.run_cycle(["cam4"])
        self.assertEqual(result.final_result, "OK")
        self.assertEqual([e for e in self.events if e[0] == "capture"], [("capture", "cam1", (400, -400))])

    def test_incomplete_invalid_or_out_of_limit_point_rejects_before_any_write(self):
        self.configure()
        for pair in (None, [2000, 0], [1.5, 0], [True, 0]):
            self.store.save_point("cam4", [0, 0] if pair is None else pair, True)
            if pair is None:
                from common.safe_io import atomic_write_json
                data = self.store.read_strict(self.store.points_path)
                del data["simulation"]["cam4"]
                atomic_write_json(self.store.points_path, data)
            with self.assertRaises(ValueError):
                self.run_cycle()
            self.assertEqual(self.events, [])

    def test_corrupt_product_config_cannot_fall_back_to_no_axis(self):
        self.configure()
        self.store.points_path.write_text("{bad", encoding="utf-8")
        with self.assertRaises(ValueError):
            integration.try_motion_trigger(self.runtime, self.roles)
        self.assertEqual(self.events, [])

    def test_camera_failure_aborts_before_next_position(self):
        self.configure()
        self.store.save_park_point([-700, 800], True)
        self.store.enable_park(True, True)
        def capture(role, **kwargs):
            if len([e for e in self.events if e[0] == "capture"]) == 1:
                raise TimeoutError("camera timeout")
            return self.capture(role, **kwargs)
        self.runtime._frame_grab_service.capture_once.side_effect = capture
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.assertEqual(list(result.camera_outcomes), ["cam1"])
        self.assertIn("camera timeout", result.error_message)
        self.assertEqual([d.fp_count for d in self.drives], [2, 2])
        self.assertFalse(self.motion.drives)

    def test_move_timeout_never_captures_or_moves_to_next_point(self):
        self.configure(timeout=0.08)
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.runtime._frame_grab_service.capture_once.assert_not_called()
        self.assertEqual([d.fp_count for d in self.drives], [1, 1])
        self.assertTrue(self.motion.fault)

    def test_lost_move_reply_is_not_retried(self):
        self.configure()
        factory = self.motion.drive_factory
        def make_drive(host):
            drive = factory(host)
            if drive.index == 0:
                drive.lose_fp_reply = True
            return drive
        self.motion.drive_factory = make_drive
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.assertEqual([d.fp_count for d in self.drives], [1, 0])
        self.runtime._frame_grab_service.capture_once.assert_not_called()
        self.assertFalse(self.motion.drives)

    def test_cancellation_during_capture_does_not_move_to_next_point(self):
        self.configure()
        def capture(role, **kwargs):
            integration.request_motion_stop(self.runtime)
            return self.capture(role, **kwargs)
        self.runtime._frame_grab_service.capture_once.side_effect = capture
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.assertEqual([d.fp_count for d in self.drives], [1, 1])
        self.assertFalse(self.motion.drives)

    def test_camera_precheck_failure_does_not_connect_axes(self):
        self.configure()
        with patch.object(execution, "_precheck_for_capture_channels", return_value=(False, "missing template")):
            result = self.run_cycle()
        self.assertEqual(result.final_result, "PRECHECK_FAILED")
        self.assertEqual(self.events, [])

    def test_cleanup_failure_cannot_publish_ok_and_attempts_both_brakes(self):
        self.configure()
        def inspect(role, frame, **kwargs):
            if role == "cam1":
                original = self.drives[0].brake
                def brake(release, polarity):
                    if not release:
                        raise ConnectionError("brake failed")
                    original(release, polarity)
                self.drives[0].brake = brake
            return self.inspect(role, frame, **kwargs)
        self.runtime._inspect_frame.side_effect = inspect
        result = self.run_cycle(["cam1"])
        self.assertEqual(result.final_result, "NG")
        self.assertIn("brake failed", result.error_message)
        self.assertIn(("brake", 1, False), self.events)
        self.assertTrue(self.motion.drives)
        self.runtime._tower_light_controller.show_ok.assert_not_called()

    def test_real_mode_requires_io_and_clear_curtain_even_when_reset_is_pressed(self):
        self.configure("servo")
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.assertEqual(self.events, [])
        io = SimpleNamespace(is_open=True, board=Mock())
        self.runtime._io_controller = io
        for word in (0, 1 << 5):
            io.board.read_di_word.return_value = word
            result = self.run_cycle()
            self.assertEqual(result.final_result, "NG")
            self.assertEqual(self.events, [])

    def test_safety_dropout_during_inspection_is_latched_after_recovery(self):
        self.configure("servo")
        io = SimpleNamespace(is_open=True, board=Mock())
        io.board.read_di_word.return_value = 1 << 6
        self.runtime._io_controller = io
        def inspect(role, frame, **kwargs):
            io.board.read_di_word.return_value = 0
            self.assertTrue(self.motion.cancel.wait(2), "safety monitor did not detect dropout")
            io.board.read_di_word.return_value = 1 << 6
            return self.inspect(role, frame, **kwargs)
        self.runtime._inspect_frame.side_effect = inspect
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.assertIn("DI6", result.error_message)
        self.assertEqual([d.fp_count for d in self.drives], [1, 1])
        self.assertFalse(self.motion.drives)

    def test_shutdown_cancellation_before_start_prevents_connection(self):
        self.configure()
        integration.request_motion_stop(self.runtime)
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.assertEqual(self.events, [])

    def test_independent_axis_mode_preserves_camera_and_light_settings(self):
        self.configure()
        plan = build_capture_plan({"capture_mode": "independent"}, configured_roles=["cam1"])
        with patch.object(integration, "runtime_capture_plan", return_value=plan), patch.object(
            execution, "_apply_capture_channel_camera_settings"
        ) as apply_settings:
            result = self.run_cycle(["cam1"])
        self.assertEqual(result.final_result, "OK")
        apply_settings.assert_not_called()
        self.runtime._light_controller.set_camera_light_mode.assert_not_called()


if __name__ == "__main__":
    unittest.main()

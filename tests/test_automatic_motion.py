import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from application.runtime import execution, motion as integration
from application.runtime.capture_plan import build_capture_plan
from application.runtime.controller import RuntimeController
from devices.m56_servo import SimDrive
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
        self.assertEqual([e for e in self.events if e[0] == "capture"], [
            ("capture", "cam1", (i * 100, -i * 100)) for i in range(1, 5)
        ])
        self.assertLess(self.events.index(("opcode", 1, 0x9f)), self.events.index(("brake", 0, True)))
        for i in range(1, 4):
            self.assertLess(self.events.index(("inspect", f"cam{i}")),
                            self.events.index(("target", 0, (i + 1) * 100)))
        self.assertEqual(self.events[-4:], [("brake", 0, False), ("brake", 1, False), ("close", 0), ("close", 1)])
        self.assertFalse(self.motion.drives)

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

    def test_real_mode_requires_io_and_both_safety_inputs(self):
        self.configure("servo")
        result = self.run_cycle()
        self.assertEqual(result.final_result, "NG")
        self.assertEqual(self.events, [])
        io = SimpleNamespace(is_open=True, board=Mock())
        self.runtime._io_controller = io
        for word in (0, 1 << 5, 1 << 6):
            io.board.read_di_word.return_value = word
            result = self.run_cycle()
            self.assertEqual(result.final_result, "NG")
            self.assertEqual(self.events, [])

    def test_safety_dropout_during_inspection_is_latched_after_recovery(self):
        self.configure("servo")
        io = SimpleNamespace(is_open=True, board=Mock())
        io.board.read_di_word.return_value = (1 << 5) | (1 << 6)
        self.runtime._io_controller = io
        def inspect(role, frame, **kwargs):
            io.board.read_di_word.return_value = 1 << 5
            self.assertTrue(self.motion.cancel.wait(2), "safety monitor did not detect dropout")
            io.board.read_di_word.return_value = (1 << 5) | (1 << 6)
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

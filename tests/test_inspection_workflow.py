import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets as W

from application.runtime import workflow as binding
from application.runtime.axis_panel import AxisPanel
from application.runtime.controller import RuntimeController
from application.runtime.execution import _run_single_multi_light_trigger
from application.runtime.motion import try_motion_trigger
from devices.io_mapping import IoMapping
from devices.io_controller import IoController
from devices.light_controller import LightController
from devices.tower_light_controller import TowerLightController
from services import inspection_workflow as wf
from services.inspection_runtime import CameraInspectionOutcome, InspectionRuntime
from services.inspection_scheduler import InspectionScheduler
from services.manual_motion import MotionSettingsStore
from services.permission_manager import PermissionManager
from services.run_state import RunState, RunStateMachine
from ui.workflow_dialog import WorkflowDialog


def ordinary(roles=("cam2", "cam1")):
    return wf.generate(roles, axis=False, trigger="foot_switch", require_box=True)


class FormatTests(unittest.TestCase):
    def test_both_examples_and_branches(self):
        normal = wf.parse(wf.example(False))
        axis = wf.parse(wf.example(True))
        self.assertEqual(normal.roles, ("cam1", "cam2", "cam3"))
        self.assertEqual(normal.preview(False)[-1], wf.BOX)
        self.assertEqual(normal.preview(True)[-1], "绿灯闪烁  500 ms")
        self.assertEqual(len(axis.preview(False)), 20)
        self.assertEqual(axis.ordered_roles(["cam4", "cam1"]), ["cam1", "cam4"])
        self.assertEqual(len(axis.preview(False, ["cam4", "cam1"])), 14)
        with self.assertRaises(ValueError):
            normal.ordered_roles(["cam1", "cam2"])
        with self.assertRaises(ValueError):
            axis.ordered_roles([])
        with self.assertRaises(ValueError):
            wf.parse(wf.example(True).replace(", cam4", "")).ordered_roles(["cam1", "cam4"])

    def test_reject_malformed_unsafe_unknown_or_incomplete_yaml(self):
        normal, axis = wf.example(False), wf.example(True)
        cases = ["", "abc", "# " + "x" * wf.MAX_BYTES, "[" * 20 + "]" * 20,
                 "!!python/object/apply:os.system ['invalid']", "a: &a [*a]", "a: [",
                 normal + "\n设备: 1", normal + "\nextra: true", normal + "\n---\na: 1",
                 normal.replace("cam1", "cam2"), normal.replace("cam3", "cam5"),
                 normal.replace("版本: 1", "版本: 2"), normal.replace("500", "false"),
                 normal.replace("500", "10001"), normal.replace("跟随设备", "0300"),
                 normal.replace("io_mapping.json", "../other.json"),
                 normal.replace("保存记录", "跳过"), normal.replace("上升沿", "下降沿"),
                 normal.replace(wf.BOX, "解除锁定"), axis.replace("等待定位完成", "直接拍照"),
                 axis.replace("当前通道", "cam1"), axis.replace("start_then_pedal", "foot_switch"),
                 axis.replace("双轴准备", "写入DO"), axis.replace("motion_axes.json", "other")]
        for i, data in enumerate(cases):
            with self.subTest(i=i), self.assertRaises(ValueError):
                wf.parse(data)

    def test_tower_overrides_do_not_leak_to_next_cycle(self):
        tower = TowerLightController(Mock(), ok_flash_ms=100, ng_flash_ms=200, ng_buzzer_ms=0)
        with patch.object(tower, "_flash_result") as flash, patch.object(tower, "_pulse_buzzer") as beep:
            normal = wf.parse(wf.example(False).replace("跟随设备", "300"))
            normal.show_result(tower, True)
            normal.show_result(tower, False)
            wf.parse(wf.example(True).replace("跟随设备", "300")).show_result(tower, False)
            tower.show_ok()
            tower.show_ng()
            self.assertEqual([c.kwargs["flash_s"] for c in flash.call_args_list], [.5, .5, .2, .1, .2])
            self.assertEqual(beep.call_args_list, [call(.3), call(.3)])


class WorkflowFixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "product"
        self.path.mkdir()
        self.store = MotionSettingsStore(self.path.parent / "axes.json", self.path)
        self.roles = ["cam1", "cam2"]
        self.runtime = rt = SimpleNamespace(
            _session=SimpleNamespace(product_dir=self.path), io_profile="legacy", _io_controller=None,
            _required_roles=lambda: self.roles, _lock_on_ng=True, _panel_cycle=None,
            _reject_pending_ng=Mock(return_value=False), _sync_camera_settings_store_path=Mock(),
            _reload_runtime_context=Mock(), logAppended=Mock(), triggerResultReady=Mock(),
            _build_pending_runtime_result=Mock(), previewCycleStarted=Mock(), _update_status=Mock(),
            _finalize_trigger_outcome=Mock(), _frame_grab_service=Mock(), _light_controller=Mock(),
            _tower_light_controller=Mock(), _permission_manager=PermissionManager("test"))
        rt._scheduler = InspectionScheduler(RunStateMachine(), rt._permission_manager)
        rt._frame_grab_service.roles.return_value = self.roles
        rt._inspect_frame = Mock(side_effect=lambda role, *args, **kwargs: CameraInspectionOutcome(role, "OK"))
        rt._runner = InspectionRuntime(scheduler=rt._scheduler, permission_manager=rt._permission_manager,
                                      frame_grab_service=rt._frame_grab_service, light_controller=rt._light_controller,
                                      tower_light_controller=rt._tower_light_controller, inspect_callback=rt._inspect_frame)


class ProductTests(WorkflowFixture):
    def test_fixed_buzzer_always_wins_over_obsolete_setting(self):
        rt = self.runtime
        source = ordinary().replace("跟随设备", "300")
        wf.save_product(self.path, source, None)
        for old_preference in (0, 1):
            rt._tower_light_settings = dict(ng_buzzer_ms=2000, prefer_device_buzzer=old_preference)
            resolved, _ = binding.resolve_workflow(rt, self.roles)
            controller = TowerLightController(Mock(), ng_buzzer_ms=2000)
            self.addCleanup(controller.close)
            resolved.show_result(controller, False)
            self.assertEqual(controller._buzzer_timer.interval, .3)
            preview = wf.parse(source).preview(False, tower_settings=rt._tower_light_settings)
            self.assertIn("蜂鸣器鸣响  300 ms", preview)
            controller.close()

    def test_all_result_actions_can_follow_device_timings(self):
        settings = dict(ok_flash_ms=420, ng_flash_ms=720, ng_buzzer_ms=2000)
        workflow = wf.parse(ordinary().replace("500", "跟随设备"))
        self.assertIn("绿灯闪烁  跟随设备  420 ms", workflow.preview(True, tower_settings=settings))
        ng = workflow.preview(False, tower_settings=settings)
        self.assertIn("红灯闪烁  跟随设备  720 ms", ng)
        self.assertIn("蜂鸣器鸣响  跟随设备  2000 ms", ng)
        tower = TowerLightController(Mock(), **settings)
        with patch.object(tower, "_flash_result") as flash, patch.object(tower, "_pulse_buzzer") as beep:
            workflow.show_result(tower, True)
            workflow.show_result(tower, False)
        self.assertEqual([c.kwargs["flash_s"] for c in flash.call_args_list], [.42, .72])
        beep.assert_called_once_with(2.0)

    def test_product_backup_conflict_and_rollback(self):
        self.assertEqual(binding.resolve_workflow(self.runtime, self.roles), (None, self.roles))
        v1 = ordinary()
        v2 = v1.replace("500", "620")
        self.assertIsNone(wf.save_product(self.path, v1, None))
        with self.assertRaises(ValueError):
            wf.save_product(self.path, v2, None)
        with self.assertRaises(ValueError):
            wf.save_product(self.path, "bad", v1)
        first = wf.save_product(self.path, v2, v1)
        self.assertEqual(wf.read_text(first), v1)
        second = wf.save_product(self.path, None, v2)
        self.assertEqual(wf.read_text(second), v2)
        self.assertFalse((self.path / wf.FILENAME).exists())
        self.assertEqual(binding.resolve_workflow(self.runtime, self.roles), (None, self.roles))
        self.assertFalse(self.store.points_path.exists())
        self.assertFalse(self.store.machine_path.exists())

    def test_bad_active_config_blocks_trigger_before_capture_and_motion(self):
        rt = self.runtime
        with patch("application.runtime.controller.try_motion_trigger") as motion:
            for source in ("invalid", wf.example(True), ordinary(["cam1"])):
                (self.path / wf.FILENAME).write_text(source, encoding="utf-8")
                RuntimeController._run_trigger(rt)
                self.assertEqual(rt.triggerResultReady.emit.call_args.args[0], "ERROR")
            motion.assert_not_called()
        rt._frame_grab_service.capture_once.assert_not_called()
        rt._finalize_trigger_outcome.assert_not_called()

    def test_roll_back_restores_default_order_and_result_timing(self):
        rt = self.runtime
        source = ordinary().replace("500", "860")
        wf.save_product(self.path, source, None)
        outcome = RuntimeController._run_trigger(rt)
        self.assertEqual(outcome.final_result, "OK")
        rt._tower_light_controller.show_ok.assert_called_once_with(flash_ms=860)
        rt._finalize_trigger_outcome.assert_called_once()
        wf.save_product(self.path, None, source)
        self.assertEqual(RuntimeController._run_trigger(rt).final_result, "OK")
        rt._tower_light_controller.show_ok.assert_called_with()
        self.assertEqual([c.args[0] for c in rt._frame_grab_service.capture_once.call_args_list],
                         ["cam2", "cam1", "cam1", "cam2"])
        self.assertEqual(rt._scheduler.state, RunState.WaitingTrigger)
        rt._scheduler.on_capture_started(2)
        with self.assertRaises(RuntimeError):
            rt._scheduler.on_capture_started(1)

    def test_ordinary_ng_lock_kept_and_no_disconnected_camera_skipped(self):
        rt = self.runtime
        rt._frame_grab_service.roles.return_value = ["cam1"]
        wf.save_product(self.path, ordinary(), None)
        RuntimeController._run_trigger(rt)
        rt._frame_grab_service.capture_once.assert_not_called()
        rt._frame_grab_service.roles.return_value = self.roles
        rt._inspect_frame.side_effect = lambda role, *_: CameraInspectionOutcome(role, "NG")
        outcome = RuntimeController._run_trigger(rt)
        self.assertEqual(outcome.final_result, "NG")
        rt._tower_light_controller.show_ng.assert_called_once_with(flash_ms=500, buzzer_ms=None)
        self.assertEqual(rt._scheduler.state, RunState.LockedByNg)
        self.assertFalse(rt._scheduler.begin_precheck().allowed)

    def test_shared_camera_keeps_channel_light_binding_on_reorder(self):
        rt = self.runtime
        channels = [{"role": r, "physical_role": "cam1", "light_output": f"DO_LIGHT_CAM{i}",
                     "stable_delay_ms": 0} for i, r in enumerate(self.roles, 1)]
        rt._camera_settings_store = SimpleNamespace(load_capture_config=lambda: {
            "capture_mode": "flexible", "capture_channels": channels})
        self.assertIn("光源 2", binding.preview_routes(rt, self.roles)["cam2"])
        rt._run_single_multi_light_trigger = lambda *a, **kw: _run_single_multi_light_trigger(rt, *a, **kw)
        wf.save_product(self.path, ordinary(), None)
        with patch("application.runtime.execution._precheck_for_capture_channels", return_value=(True, "")), \
             patch("application.runtime.execution._apply_capture_channel_camera_settings"):
            result = RuntimeController._run_trigger(rt)
        self.assertEqual(list(result.camera_outcomes), ["cam2", "cam1"])
        self.assertEqual(rt._light_controller.prepare_capture.call_args_list, [call(2), call(1)])
        self.assertEqual(rt._light_controller.finish_capture.call_args_list, [call(2), call(1)])
        self.assertEqual([c.args[0] for c in rt._frame_grab_service.capture_once.call_args_list], ["cam1", "cam1"])

    def test_require_ng_box_and_matching_mode_and_valid_points(self):
        rt = self.runtime
        rt._lock_on_ng = False
        with self.assertRaisesRegex(ValueError, "NG 锁定"):
            binding.validate_product(rt, wf.parse(ordinary()), self.roles)
        self.store.save_automatic_mode("simulation")
        with self.assertRaisesRegex(ValueError, "普通接线"):
            binding.validate_product(rt, wf.parse(ordinary()), self.roles)
        generated = wf.parse(binding.generate_for_product(rt))
        self.assertEqual(generated.ng_action, wf.LOCK)
        self.assertEqual(generated.motion_mode, "simulation")
        with self.assertRaisesRegex(ValueError, "示教点"):
            binding.product_preview(rt, generated)
        for role in self.roles:
            self.store.save_point(role, [0, 0], True)
        preview = binding.product_preview(rt, generated)
        self.assertEqual(preview["enabled"], self.roles)
        self.assertIn("(0, 0)", generated.preview(True, **preview)[2])
        self.assertNotIn("避让点", str(generated.preview(True, **preview)))
        self.assertEqual(self.store.automatic_mode(), "simulation")

    def test_axis_panel_checks_workflow_before_start_and_requires_restart_on_change(self):
        rt = self.runtime
        rt.io_profile = "axis"
        rt._io_controller = Mock(mapping=IoMapping.from_json_file(
            Path(__file__).resolve().parents[1] / "config/defaults/io_mapping_axis.json"))
        self.store.save_automatic_mode("servo")
        source = wf.example(True).replace("cam1, cam2", "cam2, cam1")
        wf.save_product(self.path, source, None)
        panel = AxisPanel(rt, rt._io_controller)
        cycle = Mock(points={"cam2": (1, 2), "cam1": (3, 4)})
        cycle.start.side_effect = lambda: setattr(panel, "draining", True)
        with patch("application.runtime.execution._precheck_for_capture_channels", return_value=(True, "")), \
             patch("application.runtime.axis_panel._new_cycle", return_value=cycle) as make:
            panel.run()
            self.assertEqual(make.call_args.args[-1], ["cam2", "cam1"])
            cycle.start.assert_called_once()
            self.assertEqual(cycle.workflow, wf.parse(source))
            rt._panel_cycle = cycle
            with self.assertRaisesRegex(RuntimeError, "重新启动"):
                try_motion_trigger(rt, self.roles, workflow=wf.parse(wf.example(True)))
            panel.draining = False
            wf.save_product(self.path, source.replace("start_then_pedal", "start_or_pedal"), source)
            panel.run()
            make.assert_called_once()


class WorkflowIOTests(WorkflowFixture):
    def setUp(self):
        super().setUp()
        self.roles[:] = ["cam1"]
        self.rt = rt = self.runtime
        self.mapping = binding._mapping(rt)
        self.trace = []
        self.inputs = {0: False, 1: True, 2: False, 3: True}
        self.board = Mock(is_open=True)
        self.board.write_do_channel.side_effect = lambda n, v: self.trace.append(("out", n, v))
        self.board.read_di_channel.side_effect = self.inputs.__getitem__
        rt._io_controller = IoController(self.board, self.mapping)
        rt._light_controller = rt._runner.light_controller = LightController(rt._io_controller)
        rt._axis_stop_requested = threading.Event()
        rt._frame_grab_service.capture_once.side_effect = lambda role, **kw: self.trace.append(("shot", role))
        rt._finalize_trigger_outcome.side_effect = lambda result, *a, **kw: self.trace.append(("record", result.final_result))
        self.source = wf.io_example().replace("延时: 100", "延时: 1").replace("时长: 300", "时长: 2")

    def run_yaml(self, source, origin=None):
        (self.path / wf.FILENAME).write_text(source, encoding="utf8")
        return RuntimeController._run_trigger(self.rt, origin)

    def test_example_captures_once_then_pulses_active_low_and_runs_else(self):
        for flag in (True, False):
            self.trace.clear()
            self.inputs[1] = flag
            self.assertEqual(self.run_yaml(self.source).final_result, "OK")
            pulses = [("out", 7, False)] if flag else []
            self.assertEqual(self.trace, [
                ("out", 3, False), ("out", 4, True), ("out", 6, True), ("shot", "cam1"),
                ("out", 3, True), ("record", "OK"), *pulses, ("out", 7, True)])
        self.assertEqual(self.rt._tower_light_controller.show_ok.call_count, 2)

    def test_timeout_skips_capture_and_rolls_output_back(self):
        self.inputs[3] = False
        source = self.source.replace("超时: 3000", "超时: 2").replace(
            "  - 等待输入", "  - 输出开启: 结果反馈\n  - 等待输入")
        outcome = self.run_yaml(source)
        self.assertIn("超时", outcome.error_message)
        self.assertEqual(self.trace, [("out", 7, False), ("out", 7, True), ("record", "NG")])
        self.assertTrue(self.rt._permission_manager.is_locked)

    def test_camera_exception_turns_light_and_custom_output_off(self):
        self.rt._frame_grab_service.capture_once.side_effect = RuntimeError("camera failed")
        outcome = self.run_yaml(self.source.replace("  - 等待输入", "  - 输出开启: 结果反馈\n  - 等待输入"))
        self.assertIn("camera failed", outcome.error_message)
        self.assertEqual(self.trace[-3:], [("out", 3, True), ("out", 7, True), ("record", "NG")])

    def test_ng_feedback_holds_until_scheduler_accepts_fresh_box_edge(self):
        rt = self.rt
        rt._inspect_frame.side_effect = lambda role, *_: CameraInspectionOutcome(role, "NG")
        def write(n, v):
            self.trace.append(("out", n, v))
            if n == 7 and not v:
                self.assertTrue(rt._permission_manager.is_locked)
                self.assertFalse(rt._scheduler.release_from_ng_box(0))
                self.assertTrue(rt._scheduler.release_from_ng_box(time.time() + .01))
        self.board.write_do_channel.side_effect = write
        result = self.run_yaml(self.source)
        self.assertEqual(result.final_result, "NG")
        self.assertEqual(self.trace[-3:], [("record", "NG"), ("out", 7, False), ("out", 7, True)])
        self.assertEqual(rt._scheduler.state, RunState.ReleasedPendingConsume)

    def test_stop_during_result_pulse_preserves_record_and_cleans_up(self):
        def write(n, v):
            self.trace.append(("out", n, v))
            if n == 7 and not v:
                self.rt._axis_stop_requested.set()
        self.board.write_do_channel.side_effect = write
        self.assertIsNone(self.run_yaml(self.source))
        self.assertEqual(self.trace[-3:], [("record", "OK"), ("out", 7, False), ("out", 7, True)])
        self.rt._finalize_trigger_outcome.assert_called_once()
        self.assertEqual(self.rt.triggerResultReady.emit.call_args.args[0], "ERROR")
        self.assertTrue(self.rt._permission_manager.is_locked)

    def test_bad_io_is_rejected_before_writes_including_unselected_branch(self):
        for old, new in [("reserved_out_1", "tower_green"), ("reserved_out_1", "buzzer"),
                         ("相机1光源", "相机2光源"), ("结果反馈: reserved_out_1", "结果反馈: unknown"),
                         ("输出关闭: 结果反馈", "输出关闭: DO0"), ("输出关闭: 结果反馈", "输出关闭: light_cam1"),
                         ("输出关闭: 结果反馈", "输出关闭: tower_blue"), ("信号: 工件到位", "信号: ng_box"),
                         ("信号: foot_switch", "信号: safety_ok"), ("超时: 3000", "超时: 60001"),
                         ("延时: 1", "延时: 10001"), ("状态: 有效", "状态: 高"),
                         ("时长: 2", "时长: -3"), ("时长: 2", "时长: 2, 次数: 5"),
                         ("输出关闭: 结果反馈", "拍照检测: cam1"), ("成立:", "成立: []\n        其他:")]:
            with self.subTest(new=new):
                self.assertIsNone(self.run_yaml(self.source.replace(old, new)))
                self.assertEqual(self.rt.triggerResultReady.emit.call_args.args[0], "ERROR")
                self.assertEqual(self.trace, [])

    def test_numbered_outputs_still_follow_capture_sequence_and_feedback_mapping(self):
        source = self.source.replace("相机1光源", "DO3").replace("reserved_out_1", "DO7")
        self.assertEqual(self.run_yaml(source).final_result, "OK")
        self.assertEqual(self.trace[-2:], [("out", 7, False), ("out", 7, True)])
        self.assertEqual(self.trace.count(("shot", "cam1")), 1)
        with self.assertRaisesRegex(ValueError, "光源"):
            binding.validate_product(self.rt, wf.parse(source.replace("DO3", "DO4")), self.roles)

    def test_custom_panel_labels_and_duplicate_channel_protection(self):
        self.mapping.panel_labels = {"DO7": {"zh_CN": "站点完成"}, "DI3": {"zh_CN": "托盘到位"}}
        source = self.source.replace("输出关闭: 结果反馈", "输出关闭: 站点完成").replace("信号: 工件到位", "信号: 托盘到位")
        self.assertEqual(self.run_yaml(source).final_result, "OK")
        self.mapping.panel_labels["DO1"] = {"zh_CN": "站点完成"}
        with self.assertRaisesRegex(ValueError, "歧义"):
            binding.validate_product(self.rt, wf.parse(source), self.roles)
        data = self.mapping.to_dict()
        data["do"]["reserved_out_1"]["channel"] = 1
        self.rt._io_controller.mapping = IoMapping.from_dict(data)
        with self.assertRaisesRegex(ValueError, "重复映射"):
            binding.validate_product(self.rt, wf.parse(self.source), self.roles)

    def test_edge_snapshot_consumes_leading_wait_and_rejects_file_change(self):
        source = self.source.replace("信号: foot_switch", "信号: 工件到位")
        wf.save_product(self.path, source, None)
        event = SimpleNamespace(name="reserved_in_2", edge="rising")
        origin = binding.trigger_origin(self.rt, event)
        self.assertIsNotNone(origin)
        self.inputs[3] = False
        self.assertEqual(RuntimeController._run_trigger(self.rt, origin).final_result, "OK")
        self.assertEqual(self.board.read_di_channel.call_args_list, [call(1)])
        self.assertIsNone(self.run_yaml(self.source, origin))
        self.rt._frame_grab_service.capture_once.assert_called_once()

    def test_explicit_light_cannot_silently_fall_back_to_ui_or_strobe(self):
        self.board.is_open = False
        self.assertIsNone(self.run_yaml(self.source))
        self.board.is_open = True
        self.rt._light_controller.set_camera_light_mode(1, "line1")
        self.assertIn("板卡光源", self.run_yaml(self.source).error_message)
        self.rt._frame_grab_service.capture_once.assert_not_called()

    def test_shared_camera_and_four_channel_order_with_actions(self):
        self.roles[:] = ["cam1", "cam2", "cam3", "cam4"]
        order = ["cam1", "cam3", "cam4", "cam2"]
        channels = [{"role": r, "physical_role": "cam1", "light_output": "DO_LIGHT_CAM1",
                     "stable_delay_ms": 1} for r in self.roles]
        rt = self.rt
        rt._camera_settings_store = SimpleNamespace(load_capture_config=lambda: {
            "capture_mode": "flexible", "capture_channels": channels})
        rt._run_single_multi_light_trigger = lambda *a, **kw: _run_single_multi_light_trigger(rt, *a, **kw)
        source = ordinary(order).replace("  - 拍照检测: cam3", "  - 输出开启: reserved_out_1\n  - 拍照检测: cam3")
        with patch("application.runtime.execution._precheck_for_capture_channels", return_value=(True, "")), \
             patch("application.runtime.execution._apply_capture_channel_camera_settings"):
            outcome = self.run_yaml(source)
        self.assertEqual(list(outcome.camera_outcomes), order)
        self.assertEqual([a for a in self.trace if a[0] == "shot" or a[1] == 7],
                         [("shot", "cam1"), ("out", 7, False), *[("shot", "cam1")] * 3, ("out", 7, True)])


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def test_standalone_preview_branch_step_and_invalid_edit(self):
        dialog = WorkflowDialog()
        self.addCleanup(dialog.deleteLater)
        self.assertFalse(hasattr(dialog, "apply_button"))
        dialog.load_example(True)
        dialog.branch.setCurrentIndex(1)
        self.assertEqual(dialog.steps.count(), 20)
        dialog.step_button.click()
        self.assertTrue(dialog.steps.item(0).isSelected())
        dialog.play_button.click()
        self.assertTrue(dialog.playback.isActive())
        dialog.editor.setPlainText("broken")
        self.assertFalse(dialog.playback.isActive())
        dialog.validate()
        self.assertFalse(dialog.step_button.isEnabled())
        self.assertEqual(dialog.steps.count(), 0)

    def test_io_rehearsal_branches_and_input_timeout(self):
        dialog = WorkflowDialog()
        self.addCleanup(dialog.deleteLater)
        dialog._io_example()
        last = lambda: dialog.steps.item(dialog.steps.count() - 1).text()
        self.assertIn("输出脉冲", last())
        dialog.input_name.setCurrentText("需要反馈")
        dialog.input_level.setCurrentIndex(1)
        self.assertIn("输出关闭", last())
        dialog.branch.setCurrentIndex(1)
        self.assertIn(wf.BOX, dialog.steps.item(dialog.steps.count() - 2).text())
        dialog.input_name.setCurrentText("工件到位")
        dialog.input_level.setCurrentIndex(1)
        self.assertIn("超时", last())
        self.assertEqual(dialog.steps.count(), 3)
        dialog.load_example(False)
        self.assertTrue(dialog.input_bar.isHidden())

    def test_examples_do_not_apply_and_operator_can_restore_original(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo"
            path.mkdir()
            owner = W.QWidget()
            self.addCleanup(owner.deleteLater)
            owner.runtime_ctrl = SimpleNamespace(_session=SimpleNamespace(product_dir=path),
                                                 _required_roles=lambda: ["cam1", "cam2"],
                                                 _lock_on_ng=True, io_profile="legacy")
            owner._require_permission = Mock(return_value=True)
            owner._audit_event = Mock()
            dialog = WorkflowDialog(owner)
            self.assertFalse(dialog.apply_button.isEnabled())
            dialog._generate()
            self.assertTrue(dialog.apply_button.isEnabled())
            self.assertIsNone(wf.active_source(path))
            with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.No):
                dialog.apply_button.click()
            self.assertIsNone(wf.active_source(path))
            with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes):
                dialog.apply_button.click()
                self.assertEqual(wf.parse(wf.active_source(path)).roles, ("cam1", "cam2"))
                dialog.disable_button.click()
            self.assertEqual(owner._audit_event.call_count, 2)
            self.assertIsNone(wf.active_source(path))
            self.assertEqual(len(list((path / "workflow_history").glob("*.yaml"))), 1)

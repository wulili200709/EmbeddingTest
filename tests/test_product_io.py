import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets as W

from application.runtime import product_io
from application.runtime.axis_panel import AxisPanel
from application.runtime.controller import RuntimeController
from application.runtime.motion import begin_manual_motion, check_safety_inputs, end_manual_motion
from devices.di_poller import DiPoller
from devices.io_controller import IoController
from devices.io_mapping import IoMapping
from services import inspection_workflow as wf
from ui.shell.product_io_page import ProductIOPage
from ui.workflow_dialog import WorkflowDialog


SOURCE = """名称: TEST
触发: 脚踏开关
信号别名: {一号灯: light_cam2, 二号灯: light_cam3}
流程:
  - 开启: 一号灯
  - 延时: 5
  - 关闭: 一号灯
  - 延时: 2
  - 输出脉冲: {信号: 二号灯, 时长: 5}
"""
OUTPUTS = [call(4, False), call(4, True), call(6, False), call(6, True)]


def mapping(axis=False):
    return IoMapping.from_json_file(Path(__file__).resolve().parents[1] / "config/defaults" /
                                    ("io_mapping_axis.json" if axis else "io_mapping.json"))


class ProductIOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "TEST"
        self.path.mkdir()
        with patch("infrastructure.audit_store.default_audit_db_path", return_value=self.path / "audit.db"):
            self.rt = rt = RuntimeController(SimpleNamespace(product_dir=self.path), Mock(), Mock())
        self.addCleanup(rt.shutdown_trigger_worker)
        self.addCleanup(rt.shutdown_persistence)
        self.board = Mock(is_open=True)
        self.board.read_do_channel.return_value = True
        self.board.read_di_channel.return_value = False
        self.write = self.board.write_do_channel
        rt.io_profile = "legacy"
        rt._io_controller = IoController(self.board, mapping())
        rt._required_roles = Mock(return_value=[])
        rt._reload_runtime_context = Mock(side_effect=AssertionError("inspection not expected"))
        self.owner = W.QWidget()
        self.addCleanup(self.owner.deleteLater)
        self.owner.runtime_ctrl = rt
        self.owner._require_permission = self.owner._has_permission = Mock(return_value=True)
        self.owner._audit_event = Mock()
        self.page = ProductIOPage(self.owner)
        self.addCleanup(self.page.deleteLater)
        rt.productIOChanged.connect(self.page.update_job)
        self.enterContext(patch.object(DiPoller, "start", DiPoller._initialize_states))

    def arm(self, source=SOURCE):
        wf.save_product(self.path, source, None)
        self.assertTrue(self.page.enter())
        self.rt.set_axis_runtime_workspace(True)
        self.job = self.rt._product_io
        self.assertIsNotNone(self.job, self.page.status.text())
        self.write.assert_not_called()

    def sample(self, state, t, flush=True):
        self.board.read_di_channel.return_value = state
        monitor = self.job.monitor
        monitor._process_input(self.job.trigger.name, t)
        monitor._process_input(self.job.trigger.name, t + .08)
        if flush:
            self.app.processEvents()

    def finish(self):
        self.rt.wait_for_trigger_task()
        self.app.processEvents()

    def test_empty_product_editor_import_save_reopen_restore(self):
        dialog = WorkflowDialog(self.owner)
        dialog._io_product_example()
        self.assertIn("light_cam2", dialog.editor.toPlainText())
        self.assertTrue(dialog.apply_button.isEnabled(), dialog.status.text())
        source = SOURCE.replace("触发: 脚踏开关", "格式版本: 1").replace("流程:", "测试流程:")
        path = self.path.parent / "双灯交替.yaml"
        path.write_text(source, encoding="utf8")
        with patch.object(W.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            dialog._import()
        self.assertTrue(dialog.branch.isHidden())
        self.assertIn("触发: 脚踏开关", dialog.editor.toPlainText())
        self.assertEqual(dialog.steps.count(), 6)
        self.assertIsNone(wf.active_source(self.path))
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes) as confirm:
            dialog._save(True)
            self.assertIn("DO4", confirm.call_args.args[2])
            self.assertTrue(wf.parse(wf.active_source(self.path)).io_only)
            other = WorkflowDialog(self.owner)
            self.assertFalse(other.apply_button.isEnabled())
            other._save(False)
        self.assertIsNone(wf.active_source(self.path))
        self.assertEqual(len(list((self.path / "workflow_history").glob("*.yaml"))), 1)
        self.write.assert_not_called()

    def test_reject_unsafe_unknown_and_unmapped(self):
        for source in [SOURCE.replace("light_cam2", name) for name in ("tower_blue", "DO0", "DO5", "missing")] + [
            SOURCE + "  - 拍照检测: cam1", SOURCE + "  - 移动到示教点: cam1",
            SOURCE.replace("脚踏开关", "ng_box"), SOURCE + "设备: 1",
            SOURCE.replace("脚踏开关", "{信号: 脚踏开关, 方式: 下降沿}")]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                wf.parse(source).bind(mapping(), "legacy")
        self.write.assert_not_called()

    def test_physical_alias_and_direct_output_on_pedal(self):
        self.arm(SOURCE.replace("light_cam2", "DO4").replace("信号: 二号灯", "信号: DO6"))
        self.sample(True, 1)
        self.finish()
        self.assertEqual(self.write.call_args_list, OUTPUTS)
        self.assertIn("light_cam2", self.page.ports.text())

    def test_edge_runs_once_without_cameras_and_no_result(self):
        self.arm()
        self.sample(True, 1)
        self.finish()
        self.sample(True, 2)
        self.finish()
        self.assertEqual(self.write.call_args_list, OUTPUTS)
        self.assertIn("已完成 1 轮", self.page.status.text())
        self.sample(False, 3)
        self.sample(True, 4)
        self.finish()
        self.assertEqual(self.write.call_args_list, OUTPUTS * 2)
        self.rt._reload_runtime_context.assert_not_called()
        self.rt._required_roles.assert_not_called()
        self.assertIsNone(self.rt._runner)
        self.assertIsNone(self.rt._record_service)

    def test_already_pressed_and_custom_falling_edge(self):
        self.board.read_di_channel.return_value = True
        self.arm(SOURCE.replace("脚踏开关", "{信号: reserved_in_2, 方式: 下降沿}"))
        self.sample(True, 1)
        self.write.assert_not_called()
        self.sample(False, 2)
        self.finish()
        self.assertEqual(self.write.call_args_list, OUTPUTS)

    def test_runtime_workspace_routes_blank_product_to_io_page_and_back(self):
        from ui.shell.chrome import switch_workspace
        wf.save_product(self.path, SOURCE, None)
        window = Mock(runtime_ctrl=self.rt, product_io_page=self.page)
        window.main_pages = W.QStackedWidget()
        self.addCleanup(window.main_pages.deleteLater)
        window.runtime_page, window.tool_page = W.QWidget(), W.QWidget()
        for page in [window.tool_page, window.runtime_page, self.page]:
            window.main_pages.addWidget(page)
        switch_workspace(window, "runtime")
        self.job = self.rt._product_io
        self.assertIs(window.main_pages.currentWidget(), self.page)
        self.assertIn(f"订单号  {self.path.name}", self.page.title.text())
        self.assertTrue(self.rt._axis_runtime_workspace)
        window._activate_runtime_workspace.assert_not_called()
        self.sample(True, 1)
        self.finish()
        self.assertEqual(self.write.call_args_list, OUTPUTS)
        switch_workspace(window, "debug")
        self.assertIs(window.main_pages.currentWidget(), window.tool_page)
        self.assertIsNone(self.rt._product_io)
        wf.save_product(self.path, None, SOURCE)
        # Ordinary workspace refresh requires a full vision session. Verify the handoff.
        with patch.object(self.rt, "refresh_all_status") as refresh:
            switch_workspace(window, "runtime")
            refresh.assert_called_once()
        window._activate_runtime_workspace.assert_called_once()
        self.assertIs(window.main_pages.currentWidget(), window.runtime_page)

    def test_ng_and_permissions_block_listening(self):
        wf.save_product(self.path, SOURCE, None)
        self.owner._has_permission.return_value = False
        self.page.enter()
        self.assertIsNone(self.rt._product_io)
        self.assertIn("权限", self.page.status.text())
        self.owner._has_permission.return_value = True
        self.rt._permission_manager = Mock(is_locked=True)
        self.page.enter()
        self.assertIsNone(self.rt._product_io)
        self.assertIn("NG", self.page.status.text())
        self.write.assert_not_called()

    def test_examples_match_both_profiles_and_old_draft(self):
        for axis in [True, False]:
            m = mapping(axis)
            job = wf.parse(wf.io_product_example(m))
            _, plan = job.bind(m, "axis" if axis else "legacy")
            self.assertEqual([o.channel for o in plan.outputs], [3] if axis else [4, 6])
        data = mapping(True).to_dict()
        for k, ch in [("reserve_1", 4), ("reserve_2", 6)]:
            data["do"][k] = dict(channel=ch, active_high=False)
        old = """格式版本: 1
名称: 双灯交替
信号别名: {一号灯: reserve_1, 二号灯: reserve_2}
测试流程:
  - 输出脉冲: {信号: 一号灯, 时长: 1000}
  - 延时: 500
  - 输出开启: 二号灯
  - 延时: 2000
  - 输出关闭: 二号灯
"""
        job = wf.parse(wf.product_source(old))
        with self.assertRaisesRegex(ValueError, "未映射"):
            job.bind(mapping(), "legacy")
        trigger, plan = job.bind(IoMapping.from_dict(data), "axis")
        self.assertEqual(trigger.name, "foot_switch")
        self.assertEqual([o.channel for o in plan.outputs], [4, 6])
        self.assertEqual([a.ms for a in plan.steps], [1000, 500, 0, 2000, 0])

    def test_queued_edge_ignored_after_editor_and_workspace_exit(self):
        self.arm()
        self.sample(True, 1, False)
        self.assertFalse(begin_manual_motion(self.rt))
        end_manual_motion(self.rt)
        self.finish()
        self.sample(False, 2)
        self.sample(True, 3, False)
        self.rt.set_axis_runtime_workspace(False)
        self.finish()
        self.write.assert_not_called()

    def test_changed_file_never_runs_old_edge(self):
        self.arm()
        self.sample(True, 1, False)
        wf.save_product(self.path, SOURCE + "\n", SOURCE)
        self.app.processEvents()
        self.finish()
        self.write.assert_not_called()
        self.assertIn("变化", self.page.status.text())

    def test_occupied_output_rejected_before_first_write(self):
        self.arm()
        self.board.read_do_channel.side_effect = lambda n: n != 6
        self.sample(True, 1)
        self.finish()
        self.write.assert_not_called()
        self.assertIn("已开启", self.page.status.text())

    def test_busy_edges_do_not_queue_and_stop_cleans_up(self):
        started = threading.Event()
        self.write.side_effect = lambda *args: started.set()
        self.arm(SOURCE.replace("延时: 5", "延时: 5000"))
        self.sample(True, 1)
        self.assertTrue(started.wait(2))
        self.sample(False, 2)
        self.sample(True, 3)
        self.page.stop.click()
        self.finish()
        self.assertEqual(self.write.call_args_list, OUTPUTS[:2])
        self.assertIsNone(self.rt._product_io)
        self.assertTrue(self.page.restart.isEnabled())

    def test_timeout_protected_branches_and_cleanup(self):
        self.arm(SOURCE.replace("延时: 5", "等待输入: {信号: reserved_in_2, 超时: 5}"))
        self.board.read_di_channel.side_effect = lambda n: n == 0
        self.sample(True, 1)
        self.finish()
        self.assertEqual(self.write.call_args_list, OUTPUTS[:2])
        self.assertIn("超时", self.page.status.text())

    def test_order_switch_keeps_board_and_checks_fresh_safety_without_rearming(self):
        rt = self.rt
        rt.io_profile = "axis"
        rt._io_controller = io = IoController(self.board, mapping(True))
        rt._axis_panel = panel = AxisPanel(rt, io)
        rt._di_poller = panel
        rt._emit_io_status(True, "ready", io)
        rt._update_status = Mock()
        rt._build_pending_runtime_result = Mock()
        rt._camera_manager = camera = Mock()
        rt._light_controller = light = Mock()
        rt._tower_light_controller = tower = Mock()
        rt._axis_motion = motion = Mock(drives=[Mock(), Mock()])
        panel.armed = True
        panel.pending = old_request = object()
        self.board.read_di_word.return_value = 104
        panel.poll(dict(safety_ok=True, curtain_clear=True, machine_off=False, machine_on=False), 1)
        epoch = panel.reset_epoch
        rt.prepare_product_switch()
        camera.close.assert_called_once()
        motion.safe_close.assert_called_once()
        light.turn_off_all.assert_called_once()
        tower.all_off.assert_called_once()
        self.board.close.assert_not_called()
        self.board.open.assert_not_called()
        self.assertIs(rt._io_controller, io)
        self.assertIs(rt._axis_panel, panel)
        self.assertIsNone(rt._di_poller)
        self.assertTrue(rt._io_ready)
        self.assertFalse(panel.closed.is_set())
        self.assertFalse(panel.armed)
        self.assertIsNone(panel.pending)
        self.assertGreater(panel.reset_epoch, epoch)
        panel.accept(old_request)
        self.assertFalse(panel.active)
        self.assertFalse(begin_manual_motion(rt))
        self.assertEqual(check_safety_inputs(rt, manual_reset=True), (panel, panel.reset_epoch))
        self.board.read_di_word.return_value = 104 & ~(1 << 6)
        with self.assertRaisesRegex(RuntimeError, "光栅未就绪"):
            check_safety_inputs(rt, manual_reset=True)
        end_manual_motion(rt)

    def test_order_switch_does_not_open_a_missing_board_or_allow_manual_reset(self):
        rt = self.rt
        rt.io_profile = "axis"
        rt._io_controller = None
        rt._update_status = Mock()
        rt._build_pending_runtime_result = Mock()
        rt._try_create_io_controller = Mock()
        rt.prepare_product_switch()
        rt._try_create_io_controller.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "报警复位.*I/O 板连接"):
            check_safety_inputs(rt, manual_reset=True)

    def test_order_switch_disarms_io_workflow_and_discards_queued_pedal(self):
        self.arm()
        self.sample(True, 1, flush=False)
        self.rt._update_status = Mock()
        self.rt._build_pending_runtime_result = Mock()
        self.rt.prepare_product_switch()
        self.finish()
        self.assertIsNone(self.rt._product_io)
        self.board.close.assert_not_called()
        self.write.assert_not_called()

    def test_axis_pedal_without_camera_or_motion_stops_on_curtain(self):
        rt = self.rt
        rt.io_profile = "axis"
        rt._io_controller = IoController(self.board, mapping(True))
        rt._axis_panel = panel = AxisPanel(rt, rt._io_controller)
        self.board.read_di_word.return_value = 104
        self.arm("名称: 轴工位试灯\n触发: 脚踏开关\n流程:\n  - 开启: light_cam1\n  - 延时: 5000")
        levels = dict(safety_ok=True, curtain_clear=True, machine_off=False, machine_on=False, foot_switch=False)
        def sample(t, **updates):
            levels.update(updates)
            panel.poll(levels, t)
            panel.poll(levels, t + .08)
            self.app.processEvents()
        sample(1)
        sample(2, machine_on=True)
        self.write.assert_not_called()
        sample(3, machine_on=False)
        started = threading.Event()
        self.write.side_effect = lambda *args: started.set()
        sample(4, foot_switch=True)
        self.assertTrue(started.wait(2), self.page.status.text())
        sample(5, curtain_clear=False)
        self.finish()
        self.assertEqual(self.write.call_args_list, [call(3, False), call(3, True)])
        self.assertFalse(panel.active)
        self.assertIsNone(rt._panel_cycle)

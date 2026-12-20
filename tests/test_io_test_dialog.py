import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets as W

from application.runtime.axis_panel import AxisPanel
from application.runtime.hardware import _close_io_controller
from application.runtime.io_test import TestConnection as Connection
from devices.io_controller import IoController
from devices.io_mapping import IoMapping
from devices.tower_light_controller import TowerLightController
from services.inspection_workflow import parse
from services.io_test import compile_test, example, run_test
from ui.io_test_dialog import IOTestDialog, open_io_test


def mapping(axis=False):
    folder = Path(__file__).resolve().parents[1] / "config" / "defaults"
    return IoMapping.from_json_file(folder / ("io_mapping_axis.json" if axis else "io_mapping.json"))


def fixture(axis=False):
    board = Mock(is_open=True)
    board.read_do_channel.return_value = True
    board.read_di_word.return_value = (1 << 3) | (1 << 5) | (1 << 6)
    io = IoController(board, mapping(axis))
    rt = SimpleNamespace(
        _io_controller=io, _io_test=None, _axis_panel=None, _busy=False, _manual_motion_active=True,
        _trigger_lock=threading.RLock(), _trigger_future=None, _axis_stop_requested=threading.Event(),
        _tower_light_controller=None, _light_controller=None, _emit_io_status=Mock(), _io_status_detail="",
        logAppended=Mock(), io_profile="axis" if axis else "legacy",
    )
    if axis:
        rt._axis_panel = AxisPanel(rt, io)
        rt._axis_panel.state.safety = True
        rt._axis_panel.state.stop = False
    return rt, io, board


class TestSequences(unittest.TestCase):
    def test_separate_format_and_both_mapping_profiles(self):
        for axis, output in [(False, "reserved_out_1"), (True, "light_cam1")]:
            m = mapping(axis)
            for with_input in [False, True]:
                source = example(m, with_input)
                self.assertEqual(compile_test(source, m).outputs[0].name, output)
                with self.assertRaises(ValueError):
                    parse(source)
        data = mapping(True).to_dict()
        data["do"]["reserve_1"] = {"channel": 4, "active_high": False}
        m = IoMapping.from_dict(data)
        self.assertEqual(compile_test(example(m), m).outputs[0].channel, 4)

    def test_reject_protected_signals_unsafe_and_non_test_steps(self):
        m = mapping()
        source = example(m)
        for old, new in [
            ("reserved_out_1", "buzzer"), ("reserved_out_1", "DO5"),
            ("reserved_out_1", "DO15"), ("reserved_out_1", "DO16"), ("reserved_out_1", "missing"),
            ("延时: 500", "拍照检测: cam1"), ("延时: 500", "移动到示教点: cam1"),
            ("延时: 500", "等待输入: ng_box"), ("延时: 500", "保存记录"),
            ("延时: 500", "延时: 10001"), ("延时: 500", "延时: 0"),
            ("时长: 1000", "时长: 1000, 时长: 50"), ("延时: 500", "延时: &x 50"),
            ("延时: 500", "等待输入: {信号: foot_switch, 超时: 60000}\n"
             + "  - 等待输入: {信号: foot_switch, 超时: 60000}"),
        ]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                compile_test(source.replace(old, new), m)
        axis = mapping(True)
        for key in ("run_led", "stop_led", "reset_led", "DO5", "DO7", "DO8", "DO9"):
            with self.assertRaises(ValueError):
                compile_test(example(axis).replace("light_cam1", key), axis)

    def test_do0_independent_tower_alias_and_direct_actions(self):
        for axis in (True, False):
            rt, io, board = fixture(axis)
            source = """格式版本: 1
名称: 试灯
信号别名: {测试灯: DO0}
测试流程:
  - 输出脉冲: {信号: 测试灯, 时长: 2}
  - 输出开启: DO_0
  - 输出关闭: do0
"""
            plan = compile_test(source, io.mapping)
            self.assertEqual(list(plan.ports()), ["DO0   tower_red   低电平有效"])
            self.assertTrue(plan.tests_tower)
            Connection(rt, io).execute(source, plan, Mock(), Mock())
            self.assertEqual(board.write_do_channel.call_args_list, [call(0, False), call(0, True)] * 2)

    def test_do_number_checks_direction_duplicates_and_range(self):
        m = mapping()
        for step in ("等待输入: DO0", "等待输入: 测试灯", "输出开启: DI0", "输出开启: DO16",
                     "输出开启: DO-1", "输出开启: DO15", "输出关闭: DO5"):
            with self.subTest(step=step), self.assertRaises(ValueError):
                compile_test("格式版本: 1\n名称: T\n信号别名: {测试灯: DO0}\n测试流程:\n  - " + step, m)
        data = m.to_dict()
        data["do"]["reserved_out_1"]["channel"] = 0
        with self.assertRaisesRegex(ValueError, "重复映射"):
            compile_test(example(m).replace("reserved_out_1", "DO0"), IoMapping.from_dict(data))

    def test_do15_custom_mapping_active_high_and_plan_change(self):
        rt, io, board = fixture()
        data = io.mapping.to_dict()
        data["do"]["fixture_light"] = dict(channel=15, active_high=True)
        io.mapping = IoMapping.from_dict(data)
        board.read_do_channel.return_value = False
        source = "格式版本: 1\n名称: T\n测试流程:\n  - 开启: DO15"
        plan = compile_test(source, io.mapping)
        Connection(rt, io).execute(source, plan, Mock(), Mock())
        self.assertEqual(board.write_do_channel.call_args_list, [call(15, True), call(15, False)])
        data["do"]["fixture_light"]["active_high"] = False
        io.mapping = IoMapping.from_dict(data)
        with self.assertRaisesRegex(RuntimeError, "点位映射"):
            Connection(rt, io).execute(source, plan, Mock(), Mock())
        self.assertEqual(board.write_do_channel.call_count, 2)

    def test_tower_auto_writes_wait_for_diagnostic_cleanup(self):
        rt, io, board = fixture()
        tower = rt._tower_light_controller = TowerLightController(io)
        self.addCleanup(tower.close)
        source = "格式版本: 1\n名称: T\n测试流程:\n  - 开启: DO0\n  - 延时: 5000"
        plan = compile_test(source, io.mapping)
        tower.enter_inspecting()
        board.reset_mock()  # Entering the inspection state disables the buzzer.
        with self.assertRaisesRegex(RuntimeError, "指示"):
            Connection(rt, io).execute(source, plan, Mock(), Mock())
        board.write_do_channel.assert_not_called()
        tower.enter_waiting()
        board.reset_mock()
        connection = Connection(rt, io)
        attempted, resumed = threading.Event(), threading.Event()
        def auto_wait():
            attempted.set()
            tower.enter_waiting()
            resumed.set()
        auto = threading.Thread(target=auto_wait, daemon=True)
        def on_write(channel, level):
            if not level:
                auto.start()
                self.assertTrue(attempted.wait(2))
                connection.cancel.set()
            self.assertFalse(resumed.is_set())
        board.write_do_channel.side_effect = on_write
        with self.assertRaises(InterruptedError):
            connection.execute(source, plan, Mock(), Mock())
        self.assertTrue(resumed.wait(2))
        self.assertEqual(board.write_do_channel.call_args_list, [call(0, False), call(0, True), call(5, True)])

    def test_active_low_and_cleanup_of_implicit_last_output(self):
        _, io, board = fixture()
        plan = compile_test("格式版本: 1\n名称: A\n测试流程:\n  - 输出开启: 预留输出1", io.mapping)
        run_test(plan, io, threading.Event(), Mock(), Mock())
        self.assertEqual(board.write_do_channel.call_args_list, [call(7, False), call(7, True)])

    def test_input_timeout_cleans_up_and_does_not_execute_later_pulse(self):
        rt, io, board = fixture()
        board.read_di_channel.return_value = False
        source = """格式版本: 1
名称: 等待超时
测试流程:
  - 输出开启: reserved_out_1
  - 等待输入: {信号: foot_switch, 超时: 5}
  - 输出脉冲: {信号: light_cam1, 时长: 10}
"""
        with self.assertRaises(TimeoutError):
            Connection(rt, io).execute(source, compile_test(source, io.mapping), Mock(), Mock())
        self.assertEqual(board.write_do_channel.call_args_list, [call(7, False), call(7, True)])

    def test_no_writes_when_output_busy_or_connection_changed_or_locked(self):
        rt, io, board = fixture()
        source = example(io.mapping)
        plan = compile_test(source, io.mapping)
        for key, value in (("_manual_motion_active", False), ("_busy", True),
                           ("_permission_manager", Mock(is_locked=True)), ("_io_controller", None)):
            with patch.object(rt, key, value, create=True), self.assertRaises(RuntimeError):
                Connection(rt, io).execute(source, plan, Mock(), Mock())
        board.read_do_channel.return_value = False
        with self.assertRaisesRegex(RuntimeError, "已开启"):
            Connection(rt, io).execute(source, plan, Mock(), Mock())
        board.write_do_channel.assert_not_called()

    def test_axis_stop_and_safety_loss_cut_short_a_pulse(self):
        for bit in (3, 5, 6):
            rt, io, board = fixture(True)
            source = example(io.mapping)
            def write(n, value):
                if not value:
                    board.read_di_word.return_value &= ~(1 << bit)
            board.write_do_channel.side_effect = write
            with self.assertRaisesRegex(RuntimeError, "安全输入"):
                Connection(rt, io).execute(source, compile_test(source, io.mapping), Mock(), Mock())
            self.assertEqual(board.write_do_channel.call_args_list, [call(3, False), call(3, True)])

    def test_disconnect_waits_for_cleanup_before_closing_board(self):
        rt, io, board = fixture()
        started = threading.Event()
        board.write_do_channel.side_effect = lambda *_: started.set()
        session = rt._io_test = Connection(rt, io)
        source = example(io.mapping)
        errors = []
        def run():
            try:
                session.execute(source, compile_test(source, io.mapping), Mock(), Mock())
            except InterruptedError as exc:
                errors.append(str(exc))
        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(started.wait(2))
        _close_io_controller(rt)
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertTrue(errors)
        self.assertEqual(board.method_calls[-2:], [call.write_do_channel(7, True), call.close()])


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.rt, self.io, self.board = fixture()
        self.owner = W.QWidget()
        self.owner.runtime_ctrl = self.rt
        self.owner._audit_event = Mock()
        self.owner._require_permission = Mock(return_value=True)
        self.addCleanup(self.owner.deleteLater)
        self.d = IOTestDialog(self.owner)
        self.addCleanup(self.d.shutdown)

    def until(self, predicate):
        deadline = time.monotonic() + 3
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertTrue(predicate(), self.d.log.toPlainText())

    def test_do0_table_simulation_and_confirmation(self):
        d = self.d
        d.editor.setPlainText(example(self.io.mapping).replace("reserved_out_1", "DO0")
                              .replace("1000", "5").replace("500", "5"))
        d.validate()
        self.assertEqual([d.table.item(0, i).text() for i in range(3)], ["DO0", "tower_red", "低"])
        d.simulate.click()
        self.until(lambda: d.worker is None)
        self.assertIn("已关闭", d.output_cells["tower_red"].text())
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.No) as prompt:
            d.real.click()
        self.assertIn("暂停自动灯控", prompt.call_args.args[2])
        self.board.write_do_channel.assert_not_called()

    def test_simulated_input_can_change_during_wait_and_stop_mid_pulse(self):
        d = self.d
        d._example(True)
        d.simulate.click()
        self.until(lambda: "等待输入" in d.log.toPlainText())
        d.table.cellWidget(0, 3).setChecked(True)
        self.until(lambda: "已开启" in d.output_cells["reserved_out_1"].text())
        d.stop.click()
        self.until(lambda: d.worker is None)
        self.assertIn("已关闭", d.output_cells["reserved_out_1"].text())
        self.assertIn("成立", d.log.toPlainText())
        self.assertEqual(self.board.mock_calls, [])
        self.owner._audit_event.assert_not_called()

    def test_hardware_path_requires_permission_and_confirmation_then_close_stops_it(self):
        d = self.d
        d.show()
        self.owner._require_permission.return_value = False
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.No) as prompt:
            d.real.click()
            prompt.assert_not_called()
            self.owner._require_permission.return_value = True
            d.real.click()
            self.assertIn("DO7", prompt.call_args.args[2])
        self.assertIsNone(d.worker)
        self.board.write_do_channel.assert_not_called()
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes):
            d.real.click()
        self.until(lambda: self.board.write_do_channel.called)
        self.assertFalse(d.simulate.isEnabled())
        self.assertTrue(d.editor.isReadOnly())
        d.close()
        self.until(lambda: d.worker is None)
        self.assertFalse(d.isVisible())
        self.assertIsNone(self.rt._io_test)
        self.assertEqual(self.board.write_do_channel.call_args_list, [call(7, False), call(7, True)])
        self.assertEqual(self.owner._audit_event.call_count, 2)

    def test_draft_roundtrip_and_block_product_file(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(IOTestDialog, "_folder", return_value=Path(tmp)):
            target = Path(tmp) / "test.yaml"
            product = Path(tmp) / ".qr_session" / "demo" / "workflow.yaml"
            with patch.object(W.QFileDialog, "getSaveFileName", side_effect=[(str(product), ""), (str(target), "")]):
                self.d._export()
                self.assertFalse(product.exists())
                self.d._export()
            self.d._example(True)
            with patch.object(W.QFileDialog, "getOpenFileName", return_value=(str(target), "")):
                self.d._import()
            self.assertEqual(self.d.editor.toPlainText(), example(self.io.mapping))
        self.board.write_do_channel.assert_not_called()

    def test_dialog_excludes_inspection_and_releases_guard(self):
        self.rt._manual_motion_active = False
        active = []
        def close_dialog():
            active.append(self.rt._manual_motion_active)
            self.app.activeModalWidget().reject()
        QtCore.QTimer.singleShot(0, close_dialog)
        open_io_test(self.owner)
        self.assertEqual(active, [True])
        self.assertFalse(self.rt._manual_motion_active)
        self.rt._busy = True
        with patch("ui.io_test_dialog.IOTestDialog") as shown, patch.object(W.QMessageBox, "information"):
            open_io_test(self.owner)
            shown.assert_not_called()

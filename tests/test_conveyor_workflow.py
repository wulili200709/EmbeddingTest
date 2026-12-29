import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets as W

from services import conveyor_workflow as belt, inspection_workflow as wf
from services.conveyor_rehearsal import ConveyorBench, diagnose, scenarios
from ui.workflow_dialog import WorkflowDialog


def insert(source, port="DI4", target=belt.REJECT, edge="变为有效", timeout=1000):
    return belt.add_checkpoint(source, label="确认" + port, port=port, target=target, edge=edge,
                               timeout=timeout, checks=f"核对 {port} 输入端和光电指示。")


class ConveyorWorkflowTests(unittest.TestCase):
    def test_every_case_uses_domain_results(self):
        flow = wf.parse_for_editor(belt.example())
        expected = {
            "empty": "FIFO_UNDERFLOW", "reject": "ITEM_ARRIVAL_TIMEOUT",
            "result": "RESULT_NOT_READY", "good": "GOOD_OUTLET_TIMEOUT",
            "wrong": "REJECT_FAILED_WRONG_OUTLET", "jam": "JAM_DETECTED",
            "overlap": "REJECT_FAILED_WRONG_OUTLET",
        }
        self.assertEqual(set(scenarios(flow)), set(expected) | {"ok", "ng", "late", "pair"})
        for case in scenarios(flow):
            with self.subTest(case=case):
                rig = ConveyorBench(flow)
                events, fault = rig.run(case)
                state = rig.line.snapshot()
                if case in expected:
                    self.assertEqual(fault.code, expected[case])
                    self.assertEqual(fault.code, state["fault_code"])
                    self.assertFalse(rig.outputs["conveyor_run"])
                    self.assertFalse(rig.outputs[belt.VALVE])
                    self.assertTrue(rig.outputs["buzzer"])
                    self.assertIn(flow.guides[fault.code][1][0], fault.details)
                else:
                    self.assertIsNone(fault)
                    self.assertEqual(state["inflight_count"], 0)
                    self.assertEqual(len(rig.requests), 2 if case == "pair" else 1)
                    self.assertIn("1→0", " ".join(events))
                    self.assertEqual("DO3  剔除气阀开启" in " ".join(events), case in ("ng", "pair"))
                    if case == "late":
                        self.assertEqual(sum("DO4  皮带运行" in line for line in events), 2)

    def test_waste_confirmation_is_explicit(self):
        flow = wf.parse_for_editor(belt.example().replace("验证: 跟随设备", "验证: 逐件确认"))
        trace, fault = ConveyorBench(flow).run("ng")
        self.assertIsNone(fault)
        self.assertIn("DI8", "".join(trace))
        self.assertEqual(ConveyorBench(flow).run("waste")[1].code, "WASTE_OUTLET_TIMEOUT")
        self.assertNotIn("waste", scenarios(wf.parse_for_editor(belt.example())))
        self.assertNotIn("overlap", scenarios(flow))

    def test_added_points_and_reverse_results(self):
        source = insert(insert(insert(belt.example()), "DI11"), "DI12", belt.GOOD)
        flow = wf.parse_for_editor(source)
        rig = ConveyorBench(flow)
        rig.start()
        rig.feed()
        rig.advance(600)
        rig.feed()
        rig.result(1, "NG")
        rig.result(0, "OK")
        for key in ("reserved_in_4", "virtual_in_11"):
            rig.pulse(key)
            rig.pulse(key)
        self.assertEqual([item.next_point for item in rig.line.fifo], [2, 2])
        rig.pulse(belt.REJECT)
        self.assertFalse(rig.outputs[belt.VALVE])
        self.assertEqual([x.sequence_id for x in rig.line.fifo], [2])
        rig.pulse("virtual_in_12")
        rig.advance(700)
        rig.pulse(belt.GOOD)
        rig.pulse(belt.REJECT)
        self.assertTrue(rig.outputs[belt.VALVE])
        rig.advance(3001)
        state = rig.line.snapshot()
        self.assertFalse(state["fault_code"])
        self.assertEqual(state["inflight_count"], 0)
        self.assertFalse(rig.outputs[belt.VALVE])

    def test_no_skipping_previous_points_and_no_cross_item_consumption(self):
        flow = wf.parse_for_editor(insert(insert(belt.example()), "DI11"))
        for key in ("virtual_in_11", belt.REJECT):
            rig = ConveyorBench(flow)
            rig.start()
            rig.feed()
            rig.result(0, "NG")
            rig.pulse(key)
            self.assertEqual(rig.line.snapshot()["fault_code"], "CHECKPOINT_SKIPPED")
            self.assertEqual(rig.line.snapshot()["fault_input"], "reserved_in_4")
            self.assertFalse(rig.outputs[belt.VALVE])
            self.assertEqual(len(rig.line.fifo), 1)
        rig = ConveyorBench(flow)
        rig.start()
        rig.feed()
        rig.pulse("reserved_in_4")
        rig.pulse("reserved_in_4")
        self.assertEqual(rig.line.snapshot()["fault_code"], "CHECKPOINT_UNEXPECTED")

    def test_outlet_cannot_bypass_point_or_ng_guard(self):
        flow = wf.parse_for_editor(insert(belt.example(), target=belt.GOOD))
        for result, fault in [("OK", "CHECKPOINT_SKIPPED"), ("NG", "REJECT_FAILED_WRONG_OUTLET")]:
            rig = ConveyorBench(flow)
            rig.start()
            rig.feed()
            rig.result(0, result)
            rig.pulse(belt.REJECT)
            rig.advance(700)
            rig.pulse(belt.GOOD)
            self.assertEqual(rig.line.snapshot()["fault_code"], fault)

    def test_motion_clock_pause_and_old_result_after_purge(self):
        flow = wf.parse_for_editor(insert(belt.example()))
        rig = ConveyorBench(flow)
        rig.start()
        rig.feed()
        rig.advance(800)
        rig.line.handle_input_change("safety_ok", False)
        rig.advance(10000)
        rig.line.handle_input_change("safety_ok", True)
        self.assertFalse(rig.outputs["conveyor_run"])
        self.assertFalse(rig.stopped)
        rig.start()
        rig.advance(201)
        state = rig.line.snapshot()
        self.assertEqual(state["fault_code"], "CHECKPOINT_TIMEOUT")
        self.assertIn("第 1 件", diagnose(flow, state).title)
        self.assertIn("核对 DI4", diagnose(flow, state).details)
        self.assertTrue(rig.line.request_purge())
        self.assertFalse(rig.line.inspection_completed(*rig.requests[0], "OK"))
        self.assertFalse(rig.line.fifo)

    def test_inactive_edge_and_per_item_timer(self):
        flow = wf.parse_for_editor(insert(belt.example(), edge="变为无效"))
        rig = ConveyorBench(flow)
        rig.start()
        rig.feed()
        rig.advance(500)
        rig.feed()
        rig.input_level("reserved_in_4", True)
        rig.input_level("reserved_in_4", True)
        self.assertEqual(rig.line.fifo[0].next_point, 0)
        rig.input_level("reserved_in_4", False)
        self.assertEqual([x.next_point for x in rig.line.fifo], [1, 0])
        rig.advance(1001)
        self.assertIn("第 2 件", diagnose(flow, rig.line.snapshot()).title)

    def test_invalid_bindings_blocked(self):
        source = insert(belt.example())
        for old, new in [("DI4", "DI1"), ("DI4", "DI5"), ("DI4", "DI9"), ("DI4", "DO4"),
                         ("DI4", "DI16"), ("超时毫秒: 1000", "超时毫秒: 5000"),
                         ("拍照入队", "直接驱动"), ("变为有效", "下降沿"),
                         ("DO3", "DO4"), ("io_mapping_conveyor.json", "io_mapping.json"),
                         ("异常处理:", "异常处理: {}\n异常处理:"), ("DI4", "未分配")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                wf.parse_for_editor(source.replace(": " + old, ": " + new, 1)
                                    if old == "DI4" else source.replace(old, new, 1))

    def test_all_spare_channels_and_missing_signal_guides(self):
        source = belt.example()
        for port in ["DI4", "DI11", "DI12", "DI13", "DI14", "DI15"]:
            source = insert(source, port, belt.REJECT if port in ("DI4", "DI11", "DI12") else belt.GOOD)
        flow = wf.parse_for_editor(source)
        self.assertEqual(flow.free_inputs(), [])
        self.assertIsNone(ConveyorBench(flow).run("pair")[1])
        for key, point in flow.stations.items():
            if point.action == "到位确认":
                fault = ConveyorBench(flow).run("miss/" + key)[1]
                self.assertEqual(fault.code, "CHECKPOINT_TIMEOUT")
                self.assertIn(point.port, fault.title)
                self.assertIn(point.help_text, fault.details)

    def test_product_parser_and_installation_refuse_rehearsal(self):
        with tempfile.TemporaryDirectory() as folder:
            product = Path(folder)
            wf.save_product(product, wf.example(False), None)
            with self.assertRaisesRegex(ValueError, "离线"):
                wf.save_product(product, belt.example(), wf.example(False))
            self.assertEqual(wf.active_source(product), wf.example(False))
            self.assertFalse((product / "workflow_history").exists())

    def test_continuous_feed_with_reordered_results_and_both_outlets(self):
        source = insert(insert(belt.example()), "DI11", belt.GOOD)
        source = source.replace("验证: 跟随设备", "验证: 逐件确认")
        rig = ConveyorBench(wf.parse_for_editor(source))
        rig.start()
        events = []
        for index in range(1000):
            start = 800 * index
            good = index % 3 != 0
            # The second inference in each pair completes first.
            events.extend([
                (start, "feed", ()),
                (start + 300, "pulse", ("reserved_in_4",)),
                (start + (100 if index % 2 else 1100), "result", (index, "OK" if good else "NG")),
                (start + 1800, "pulse", (belt.REJECT,)),
                (start + 2550, "pulse", (belt.GOOD if good else belt.WASTE,)),
            ])
            if good:
                events.append((start + 2100, "pulse", ("virtual_in_11",)))
        for at, method, args in sorted(events):
            rig.advance(at - rig.ms)
            getattr(rig, method)(*args)
            if rig.stopped:
                self.fail(str(rig.line.snapshot()))
        self.assertEqual(len(rig.requests), 1000)
        self.assertEqual(rig.line.snapshot()["inflight_count"], 0)
        self.assertEqual(sum("DO3  剔除气阀开启" in text for text in rig.trace), 334)
        self.assertEqual(sum("DI7  良品口" in text for text in rig.trace), 666)
        self.assertEqual(sum("DI8  废料口" in text for text in rig.trace), 334)

    def test_no_good_confirmation_past_older_ng_in_guard_window(self):
        rig = ConveyorBench(wf.parse_for_editor(belt.example()))
        rig.start()
        rig.feed()
        rig.advance(800)
        rig.feed()
        rig.result(1, "OK")
        rig.result(0, "NG")
        rig.pulse(belt.REJECT)
        rig.advance(800)
        rig.pulse(belt.REJECT)
        rig.advance(750)
        rig.pulse(belt.GOOD)
        self.assertEqual(rig.line.snapshot()["fault_code"], "REJECT_FAILED_WRONG_OUTLET")


class ConveyorEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def test_no_live_mapping_or_product_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            product = Path(folder)
            wf.save_product(product, wf.example(False), None)
            owner = W.QWidget()
            self.addCleanup(owner.deleteLater)
            owner.runtime_ctrl = SimpleNamespace(_session=SimpleNamespace(product_dir=product),
                                                 _required_roles=lambda: ["cam1", "cam2"],
                                                 io_profile="legacy", _lock_on_ng=True)
            dialog = WorkflowDialog(owner)
            self.addCleanup(dialog.deleteLater)
            with patch("application.runtime.workflow._mapping", side_effect=AssertionError("live access")), \
                    patch("ui.workflow_dialog.show_mapping") as show:
                dialog.load_conveyor()
                dialog._signals()
                self.assertFalse(show.call_args.kwargs["live"])
                self.assertIsNotNone(show.call_args.kwargs["conveyor"])
                self.assertFalse(dialog.apply_button.isEnabled())
                self.assertFalse(dialog.disable_button.isEnabled())
                dialog._save(True)
                dialog._save(False)
                self.assertEqual(wf.active_source(product), wf.example(False))
            dialog.load_example(True)
            self.assertTrue(dialog.disable_button.isEnabled())
            self.assertIsNone(dialog.conveyor.flow)
            self.assertTrue(dialog.conveyor.case.isHidden())

    def test_add_save_reimport_locate_and_play(self):
        dialog = WorkflowDialog()
        self.addCleanup(dialog.deleteLater)
        dialog.load_conveyor()
        panel = dialog.conveyor

        def fill():
            form = self.app.activeModalWidget()
            form.name.setText("中段光电")
            form.checks.setText("先核对中段光电指示灯")
            form.accept()

        QtCore.QTimer.singleShot(0, fill)
        panel.add_button.click()
        self.assertTrue(dialog.editor.document().isModified())
        self.assertIn("中段光电", dialog.editor.toPlainText())
        self.assertIn("# 电平", dialog.editor.toPlainText())
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "demo.yaml")
            with patch.object(W.QFileDialog, "getSaveFileName", return_value=(path, "")):
                dialog._export()
            dialog.load_example(False)
            with patch.object(W.QFileDialog, "getOpenFileName", return_value=(path, "")):
                dialog._import()
            panel.case.setCurrentIndex(panel.case.findData("miss/reserved_in_4"))
            self.assertIn("先核对中段光电指示灯", panel.details.toPlainText())
            panel.locate.click()
            self.assertIn("中段光电", dialog.editor.textCursor().selectedText())
            panel.case.setCurrentIndex(panel.case.findData("reject"))
            panel.locate.click()
            self.assertIn("ITEM_ARRIVAL_TIMEOUT", dialog.editor.textCursor().selectedText())
            dialog.play_button.click()
            self.assertTrue(dialog.playback.isActive())
            dialog.editor.setPlainText("无效")
            self.assertFalse(dialog.playback.isActive())
            self.assertTrue(panel.box.isHidden())
            self.assertEqual(dialog.steps.count(), 0)

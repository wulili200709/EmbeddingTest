"""Offline UI and on-disk compatibility checks for the bilingual workflow dialogs."""
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets as W

from services import inspection_workflow as wf
from ui import i18n
from ui.conveyor_preview import AddPointDialog
from ui.io_test_dialog import IOTestDialog
from ui.workflow_dialog import WorkflowDialog
from ui.workflow_errors import error_text


class WorkflowLanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.addCleanup(i18n.set_language, i18n.language_code(), persist=False)
        i18n.set_language("en_US", persist=False)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.product = self.root / ".qr_session" / "product"
        self.product.mkdir(parents=True)
        self.owner = W.QWidget()
        self.addCleanup(self.owner.deleteLater)
        self.owner.runtime_ctrl = SimpleNamespace(
            _session=SimpleNamespace(product_dir=self.product),
            _required_roles=lambda: ["cam1", "cam2"], io_profile="legacy", _lock_on_ng=True,
            _io_controller=None)
        self.enterContext(patch.object(W.QMessageBox, "warning", side_effect=AssertionError("Unexpected warning")))
        self.owner._require_permission = Mock(return_value=True)
        self.owner._audit_event = Mock()

    def dialog(self, owner=None):
        d = WorkflowDialog(owner)
        self.addCleanup(d.deleteLater)
        return d

    def assert_english(self, *values):
        for value in values:
            self.assertNotRegex(value, r"[\u4e00-\u9fff]")

    def check_steps(self, d):
        self.assertGreater(d.steps.count(), 0)
        self.assert_english(d.source.text(), d.plan_label.text(), d.status.text(),
                            d.pane.guide.toPlainText(), d.product_label.text(),
                            *[d.steps.item(i).text() for i in range(d.steps.count())])

    def test_examples_and_mapping_follow_shell_without_rewriting_source(self):
        d = self.dialog()
        self.assertIn("Inspection workflow", d.windowTitle())
        self.assert_english(*[b.text() for b in d.findChildren(W.QPushButton)])
        tables = []

        def inspect(dialog):
            table = dialog.findChild(W.QTableWidget)
            tables.append(dialog.windowTitle())
            self.assertGreater(table.rowCount(), 0)
            self.assert_english(dialog.windowTitle(), *[table.horizontalHeaderItem(i).text()
                                                      for i in range(table.columnCount())])
            self.assert_english(*[table.item(r, c).text() for r in range(table.rowCount())
                                  for c in range(table.columnCount())])

        for load in (lambda: d.load_example(False), lambda: d.load_example(True),
                     d._io_example, d._io_product_example, d.load_conveyor):
            load()
            raw = d.editor.toPlainText()
            self.assertIn("格式版本", raw)
            self.assertTrue(d.pane.guide.isReadOnly())
            self.assertEqual(d.pane.stack.currentWidget(), d.pane.guide)
            for branch in (1, 0):
                d.branch.setCurrentIndex(branch)
                self.check_steps(d)
            d.pane.button.click()
            self.assertEqual(d.pane.stack.currentWidget(), d.editor)
            self.assertEqual("English view", d.pane.button.text())
            d.pane.button.click()
            self.assertEqual(d.editor.toPlainText(), raw)
            self.assertFalse(d.editor.document().isModified())
            with patch.object(W.QDialog, "exec", inspect):
                d._signals()
        self.assertEqual(len(tables), 5)
        self.assertIn("Conveyor I/O (simulated)", tables)
        i18n.set_language("zh_CN", persist=False)
        zh = self.dialog()
        self.assertIn("检测流程", zh.windowTitle())
        self.assertIsNone(zh.pane.guide)
        self.assertEqual(zh.editor.toPlainText(), wf.example(False).replace("\r\n", "\n"))
        self.assertIn("脚踏", zh.steps.item(0).text())

    def test_opening_deployed_yaml_leaves_bytes_unchanged(self):
        target = self.product / wf.FILENAME
        raw = ("# 现场参数\r\n" + wf.generate(["cam1", "cam2"], axis=False, trigger="foot_switch",
                                     require_box=True).replace("\n", "\r\n")).encode("utf-8-sig")
        target.write_bytes(raw)
        for language in ("en_US", "zh_CN"):
            i18n.set_language(language, persist=False)
            d = self.dialog(self.owner)
            if d.pane.guide is not None:
                d.pane.toggle()
                d.pane.toggle()
            d.validate()
            self.assertFalse(d.apply_button.isEnabled())
            self.assertFalse(d.editor.document().isModified())
            d.reject()
            self.assertEqual(target.read_bytes(), raw)
        self.assertFalse((self.product / "workflow_history").exists())

    def test_product_roundtrip_and_timing_link(self):
        d = self.dialog(self.owner)
        d._generate()
        self.assertTrue(d.apply_button.isEnabled())
        source = d.editor.toPlainText()
        self.assertEqual(wf.parse(source).roles, ("cam1", "cam2"))
        self.assertIn("Channel", d.steps.item(1).text())
        self.assertIn("green", d.pane.guide.toPlainText().lower())
        output = self.root / "draft.yaml"
        with patch.object(W.QFileDialog, "getSaveFileName", return_value=(str(output), "")):
            d._export()
        self.assertEqual(output.read_text(encoding="utf8"), source)
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes) as prompt:
            d.apply_button.click()
            self.assert_english(*prompt.call_args.args[1:3])
            self.assertEqual(wf.active_source(self.product), source)
            again = self.dialog(self.owner)
            self.assertFalse(again.apply_button.isEnabled())
            again.focus_timing("绿灯闪烁")
            self.assertEqual(again.pane.stack.currentWidget(), again.editor)
            self.assertEqual(again.editor.textCursor().selectedText(), "500")
            self.assertFalse(again.editor.document().isModified())
            again.disable_button.click()
        self.assertIsNone(wf.active_source(self.product))
        history, = (self.product / "workflow_history").glob("*.yaml")
        self.assertEqual(history.read_text(encoding="utf-8"), source)

    def test_original_signal_identity_and_timeout(self):
        d = self.dialog()
        d._io_example()
        self.assertEqual(d.input_name.currentText(), "Part present")
        self.assertEqual(d.input_name.currentData(), "工件到位")
        d.input_level.setCurrentIndex(1)
        self.assertFalse(d.simulated["工件到位"])
        self.assertIn("Timed out", d.steps.item(d.steps.count() - 1).text())
        d.input_level.setCurrentIndex(0)
        d.input_name.setCurrentIndex(d.input_name.findData("需要反馈"))
        d.input_level.setCurrentIndex(1)
        self.assertIn("Turn off", d.steps.item(d.steps.count() - 1).text())
        self.assertEqual(wf.io_example(), d.editor.toPlainText())
        d.editor.setPlainText("设备: [")
        d.validate()
        self.assertIn("line", d.status.text())
        self.assert_english(d.status.text())
        d.editor.setPlainText("bad")
        d.validate()
        self.assertIn("Device Control", d.status.text())

    def test_conveyor_faults_and_checkpoint_preserve_raw_edge_and_notes(self):
        d = self.dialog(self.owner)
        d.load_conveyor()
        p = d.conveyor
        self.assertFalse(d.apply_button.isEnabled())
        for i in range(p.case.count()):
            p.case.setCurrentIndex(i)
            self.check_steps(d)
            self.assert_english(p.case.currentText(), p.alarm.text(), p.details.toPlainText())
        p.case.setCurrentIndex(p.case.findData("reject"))
        self.assertIn("DI1", p.alarm.text())
        self.assertIn("active low", p.details.toPlainText())
        self.assertIn("Clear the line", p.details.toPlainText())
        p.locate.click()
        self.assertIn("ITEM_ARRIVAL_TIMEOUT", d.editor.textCursor().selectedText())
        self.assertEqual(d.pane.stack.currentWidget(), d.editor)
        form = AddPointDialog(d, p.flow)
        form.edge.setCurrentIndex(1)
        self.assertEqual(form.edge.currentText(), "Becomes inactive")
        self.assertEqual(form.edge.currentData(), "变为无效")
        form.name.setText("Sensor_X")
        form.checks.setText("现场核对端子 X7")
        form.accept()
        self.assertEqual(form.result(), W.QDialog.Accepted)
        self.assertIn("触发: 变为无效", form.updated)
        self.assertIn("现场核对端子 X7", form.updated)
        d._load(form.updated, "Site example")
        self.assertIn("现场核对端子 X7", d.pane.guide.toPlainText())
        p.case.setCurrentIndex(p.case.findData("miss/reserved_in_4"))
        self.assertIn("Sensor_X", p.alarm.text())
        self.assertIn("现场核对端子 X7", p.details.toPlainText())
        self.assertIn("inactive edge", p.details.toPlainText())
        p.locate.click()
        self.assertIn("Sensor_X", d.editor.textCursor().selectedText())
        self.assertFalse(d.apply_button.isEnabled())
        self.assertIsNone(wf.active_source(self.product))
        self.assertEqual(d.editor.toPlainText(), form.updated)

    def test_io_simulation_and_cancel_real_prompt(self):
        d = IOTestDialog(self.owner)
        self.addCleanup(d.shutdown)
        for with_input in (False, True):
            d._example(with_input)
            self.assert_english(d.windowTitle(), d.source.text(), d.status.text(), d.pane.guide.toPlainText())
        self.assertIn("Test sequence", d.pane.guide.toPlainText())
        self.assertEqual("Active level", d.table.horizontalHeaderItem(2).text())
        self.assertEqual("Set active", d.table.cellWidget(0, 3).text())
        d.table.cellWidget(0, 3).setChecked(True)
        d.editor.setPlainText(d.editor.toPlainText().replace("500", "5"))
        d.validate()
        d.simulate.click()
        deadline = time.monotonic() + 5
        while d.worker is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertIsNone(d.worker)
        self.assertIn("Test complete", d.status.text())
        self.assertIn("Wait for input", d.log.toPlainText())
        self.assert_english(d.log.toPlainText(), d.mode.text())
        io = SimpleNamespace(is_open=True, mapping=d._mapping())
        d.runtime._io_controller = io
        d.validate()
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.No) as prompt:
            d.start(True)
            self.assert_english(*prompt.call_args.args[1:3])
            self.assertIn("real inputs", prompt.call_args.args[2])
            self.assertIn("active low", prompt.call_args.args[2])
        self.assertIsNone(d.worker)
        self.owner._audit_event.assert_not_called()

    def test_validation_detail(self):
        for message in ("第 2 行的字段名无效或重复，设备", "DO3 buzzer 由系统管理，不能作为通用 I/O 信号",
                        "绿灯闪烁 请填 10 到 10000 之间的整数（毫秒）或「跟随设备」",
                        "此流程需要双轴接线和实体双轴定位，请按当前产品生成配置",
                        "检测流程第 3 步 应包含且只包含 拍照检测", "cam1 缺少有效的双轴绝对位置示教点"):
            self.assert_english(error_text(message))
        self.assertIn("DI12", error_text("DI12 点位越界或重复映射，无法使用 special_input"))
        self.assertEqual(error_text("Custom board error X9"), "Custom board error X9")

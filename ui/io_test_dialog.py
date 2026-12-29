"""Independent I/O test editor. Real outputs require a confirmed, single run."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets as W

from common.app_paths import packaged_embedding_test_root, writable_embedding_test_root
from common.safe_io import atomic_write_text
from devices.io_mapping import IoMapping
from services.inspection_workflow import read_text
from services.io_test import SimulatedIO, compile_test, example, run_test
from ui.workflow_text import choose, english, ports, signal, step_text, text as wt
from ui.workflow_errors import error_text
from ui.workflow_guide import EditorPane
from ui.workflow_dialog import _STYLE, _YamlColors, show_mapping


class _Worker(QtCore.QThread):
    message = QtCore.Signal(str)
    output = QtCore.Signal(str, bool)

    def __init__(self, source, plan, levels, connection):
        super().__init__()
        self.source, self.plan, self.levels = source, plan, levels
        self.connection = connection
        self.stop = connection.cancel if connection else threading.Event()
        self.error = ""
        self.elapsed = 0

    def run(self):
        started = time.monotonic()

        def log(text):
            entry = step_text(text.removeprefix("[流程] "))
            self.message.emit(f"{time.monotonic() - started:6.3f} s    {error_text(entry)}")

        def changed(name, on):
            self.output.emit(name, on)
            log(f"{name}  →  {'开启' if on else '关闭'}")

        try:
            if self.connection:
                self.connection.execute(self.source, self.plan, log, changed)
            else:
                run_test(self.plan, SimulatedIO(self.levels), self.stop, log, changed)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            log(self.error)
        finally:
            self.elapsed = time.monotonic() - started


class IOTestDialog(W.QDialog):
    def __init__(self, owner=None):
        super().__init__(owner)
        self.runtime = owner.runtime_ctrl if owner else None
        self.worker = None
        self.closing = False
        self.plan = None
        self.levels = {}
        self.output_cells = {}
        self.setWindowTitle(wt("I/O 测试流程（YAML）"))
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.resize(1060, 710)
        self.setMinimumSize(820, 530)
        self.setStyleSheet(_STYLE + """
            QPushButton#stop:enabled {background:#8b3337; border-color:#c75955; color:white;}
            QPushButton#real:enabled {background:#604522; border-color:#bd8b49; color:#ffdfac;}
            QCheckBox {color:#dae5ee; padding-left:8px; font:14px 'Microsoft YaHei UI';}
            QPlainTextEdit#log {padding:6px; font:13px 'Microsoft YaHei UI';}
        """)
        self.debounce = QtCore.QTimer(self, singleShot=True, interval=250)
        self.debounce.timeout.connect(self.validate)
        self._build()
        self._example(False)

    def _build(self):
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        header = W.QHBoxLayout()
        layout.addLayout(header)
        header.addWidget(W.QLabel(wt("I/O 测试流程"), objectName="title"))
        self.mode = W.QLabel(wt("待运行" if self.runtime else "离线模拟"), objectName="tag")
        header.addWidget(self.mode)
        header.addStretch()
        header.addWidget(W.QLabel(wt("独立运行一次   /   不拍照、不移动轴、不写入产品"), objectName="hint"))

        def button(row, title, slot, style=""):
            btn = W.QPushButton(wt(title).replace("&", "&&"))
            btn.setObjectName(style)
            btn.setAutoDefault(False)
            btn.clicked.connect(slot)
            row.addWidget(btn)
            return btn

        self.tools = W.QWidget()
        tools = W.QHBoxLayout(self.tools)
        tools.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tools)
        button(tools, "试灯示例", lambda: self._example(False))
        button(tools, "输入联动示例", lambda: self._example(True))
        button(tools, "点位表", self._signals)
        tools.addStretch()
        button(tools, "导入 YAML", self._import)
        button(tools, "另存为", self._export)

        splitter = W.QSplitter(QtCore.Qt.Horizontal)
        layout.addWidget(splitter, 1)
        left, right = W.QWidget(), W.QWidget()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([540, 450])
        editor = W.QVBoxLayout(left)
        editor.setContentsMargins(0, 0, 8, 0)
        self.source = W.QLabel(objectName="subtitle")
        self.source.setTextFormat(QtCore.Qt.PlainText)
        heading = W.QHBoxLayout()
        heading.addWidget(self.source)
        heading.addStretch()
        editor.addLayout(heading)
        self.editor = W.QPlainTextEdit()
        self.editor.setLineWrapMode(W.QPlainTextEdit.NoWrap)
        self.colors = _YamlColors(self.editor.document())
        self.indent = QtGui.QShortcut(QtGui.QKeySequence("Tab"), self.editor)
        self.indent.setContext(QtCore.Qt.WidgetShortcut)
        self.indent.activated.connect(lambda: self.editor.insertPlainText("  "))
        self.editor.textChanged.connect(self._edited)
        self.pane = EditorPane(editor, heading, self.editor)
        monitor = W.QVBoxLayout(right)
        monitor.setContentsMargins(8, 0, 0, 0)
        monitor.addWidget(W.QLabel(wt("本次测试点位"), objectName="subtitle"))
        self.table = W.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([wt(k) for k in ("点位", "映射名称", "有效电平", "模拟输入 / 输出")])
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Stretch)
        monitor.addWidget(self.table, 2)
        monitor.addWidget(W.QLabel(wt("执行日志"), objectName="subtitle"))
        self.log = W.QPlainTextEdit(objectName="log")
        self.log.setReadOnly(True)
        self.log.setPlaceholderText(wt("模拟运行按设定时长执行，可随时切换模拟输入。"))
        monitor.addWidget(self.log, 3)
        self.status = W.QLabel()
        self.status.setTextFormat(QtCore.Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        bottom = W.QHBoxLayout()
        layout.addLayout(bottom)
        self.validate_button = button(bottom, "校验流程", self.validate)
        bottom.addStretch()
        self.simulate = button(bottom, "模拟运行", lambda: self.start(False), "primary")
        self.real = button(bottom, "实机运行一次", lambda: self.start(True), "real")
        self.real.setVisible(bool(self.runtime))
        self.stop = button(bottom, "停止", self.cancel, "stop")
        self.stop.setEnabled(False)
        button(bottom, "关闭", self.reject)

    def _mapping(self):
        if self.runtime:
            from application.runtime.workflow import _mapping
            return _mapping(self.runtime)
        path = packaged_embedding_test_root(__file__) / "config" / "defaults" / "io_mapping.json"
        return IoMapping.from_json_file(path)

    def _message(self, text, color="#a7b6c7"):
        self.status.setText(wt(text))
        self.status.setStyleSheet(f"color:{color};")

    def _signals(self):
        try:
            show_mapping(self, self._mapping(), live=bool(self.runtime), test=True, standalone=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._message(error_text(exc), "#ff998e")

    def _discard(self):
        if not self.editor.document().isModified():
            return True
        return W.QMessageBox.question(self, wt("未保存的测试"), wt("放弃刚才编辑的内容？"),
                                      W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No) == W.QMessageBox.Yes

    def _load(self, text, title):
        if not self._discard():
            return
        self.levels.clear()
        self.source.setText(title)
        self.editor.setPlainText(text)
        self.editor.document().setModified(False)
        self.validate()
        self.pane.preview()

    def _example(self, with_input):
        try:
            self._load(example(self._mapping(), with_input), wt("输入联动示例" if with_input else "试灯示例"))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._message(error_text(exc), "#ff998e")

    @staticmethod
    def _folder():
        return writable_embedding_test_root(__file__) / "config" / "io_tests"

    def _import(self):
        path, _ = W.QFileDialog.getOpenFileName(self, wt("导入测试"), str(self._folder()), "YAML (*.yaml *.yml)")
        if path:
            try:
                self._load(read_text(Path(path)), Path(path).name)
            except (OSError, ValueError) as exc:
                self._message(error_text(exc), "#ff998e")

    def _export(self):
        try:
            folder = self._folder()
            folder.mkdir(parents=True, exist_ok=True)
            name, _ = W.QFileDialog.getSaveFileName(self, wt("保存测试"), str(folder / wt("试灯.yaml")), "YAML (*.yaml *.yml)")
            if not name:
                return
            path = Path(name).resolve()
            defaults = packaged_embedding_test_root(__file__) / "config" / "defaults"
            if (path.suffix.lower() not in (".yaml", ".yml") or path.is_relative_to(defaults.resolve())
                    or ".qr_session" in (p.casefold() for p in path.parts)):
                raise ValueError("请保存为独立 YAML 文件，不能写入产品或默认配置目录")
            atomic_write_text(path, self.editor.toPlainText())
            self.editor.document().setModified(False)
            self.source.setText(path.name)
            self._message(choose(f"测试草稿已保存到 {path}", f"Test draft saved to {path}"))
        except (OSError, ValueError) as exc:
            self._message(error_text(exc), "#ff998e")

    def _edited(self):
        self.plan = None
        self.simulate.setEnabled(False)
        self.real.setEnabled(False)
        self.log.clear()
        self._message("正在校验…")
        self.debounce.start()

    def _show_ports(self, plan):
        self.table.setRowCount(0)
        self.output_cells.clear()
        self.levels = {c.name: self.levels.get(c.name) or threading.Event() for c in plan.inputs}
        for prefix, ports in (("DI", plan.inputs), ("DO", plan.outputs)):
            for cfg in ports:
                row = self.table.rowCount()
                self.table.insertRow(row)
                for col, value in enumerate((f"{prefix}{cfg.channel}", cfg.name, wt("高" if cfg.active_high else "低"))):
                    self.table.setItem(row, col, W.QTableWidgetItem(value))
                if prefix == "DI":
                    level = self.levels[cfg.name]
                    check = W.QCheckBox(wt("模拟有效"))
                    check.setChecked(level.is_set())
                    check.toggled.connect(lambda on, flag=level: flag.set() if on else flag.clear())
                    self.table.setCellWidget(row, 3, check)
                else:
                    cell = W.QTableWidgetItem(wt("待运行"))
                    self.table.setItem(row, 3, cell)
                    self.output_cells[cfg.name] = cell

    def validate(self):
        self.debounce.stop()
        if self.worker:
            return
        try:
            self.plan = compile_test(self.editor.toPlainText(), self._mapping())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.plan = None
            self.table.setRowCount(0)
            self.simulate.setEnabled(False)
            self.real.setEnabled(False)
            self._message(error_text(exc), "#ff998e")
            return
        self._show_ports(self.plan)
        self.simulate.setEnabled(True)
        io = getattr(self.runtime, "_io_controller", None)
        self.real.setEnabled(bool(io and io.is_open))
        tip = wt("校验通过。模拟运行不会写入设备。")
        if self.plan.tests_tower:
            tip += wt(" 本次包含三色灯，仅限独立试灯，已开启的输出不能直接接管。")
        if self.runtime and not self.real.isEnabled():
            tip += wt("  实机测试请先在数字输入 / 输出调试中打开 I/O。")
        self._message(tip, "#7bdab2")
        return self.plan

    def start(self, real):
        if self.worker or not self.validate():
            return
        connection = None
        plan, source = self.plan, self.editor.toPlainText()
        if real:
            if not self.runtime or not self.real.isEnabled() or not self.parent()._require_permission("io.debug", wt("I/O 实机测试")):
                return
            from application.runtime.io_test import TestConnection
            connection = TestConnection(self.runtime, self.runtime._io_controller)
            desc = "\n".join(plan.ports())
            prompt = (f"实机运行一次「{plan.name}」？\n\n{desc}\n\n"
                      "请确认接线和所接负载允许试灯。运行使用真实输入，结束时关闭本次开启的输出。")
            if plan.tests_tower:
                prompt += "\n本次包含三色灯，测试期间暂停自动灯控。请确认现场人员知晓此时灯色仅用于测试。"
            if english():
                prompt = (f"Run “{signal(plan.name)}” once on the hardware?\n\n{ports(plan)}\n\n"
                          "Verify wiring and that the loads are safe to test. The test reads real inputs "
                          "and turns off the outputs it activated when it ends.")
                if plan.tests_tower:
                    prompt += ("\nAutomatic tower light control will pause. Confirm that staff know "
                               "the colors are for testing only.")
            if W.QMessageBox.question(self, wt("确认实机测试"), prompt, W.QMessageBox.Yes | W.QMessageBox.No,
                                      W.QMessageBox.No) != W.QMessageBox.Yes:
                return
            self.runtime._io_test = connection
            self.parent()._audit_event(module="I/O 测试", action="实机运行一次", target=plan.name, remark=desc)
        self.closing = False
        self.log.clear()
        self.mode.setText(wt("实机运行中" if real else "模拟运行中"))
        self._message("使用真实输入和输出，停止后等待输出关闭。" if real else "模拟运行中，可切换模拟输入。",
                      "#ffca88" if real else "#89c4ff")
        self.tools.setEnabled(False)
        self.editor.setReadOnly(True)
        self.pane.set_busy(True)
        if real:
            for row in range(len(plan.inputs)):
                self.table.cellWidget(row, 3).hide()
                self.table.setItem(row, 3, W.QTableWidgetItem(wt("读取实机")))
        for btn in (self.validate_button, self.simulate, self.real):
            btn.setEnabled(False)
        self.stop.setEnabled(True)
        worker = self.worker = _Worker(source, plan, self.levels, connection)
        worker.message.connect(self.log.appendPlainText)
        worker.output.connect(self._output)
        worker.finished.connect(self._finished)
        worker.start()

    @QtCore.Slot(str, bool)
    def _output(self, name, on):
        cell = self.output_cells[name]
        cell.setText(wt("●  已开启" if on else "○  已关闭"))
        cell.setForeground(QtGui.QColor("#7bdab2" if on else "#a7b6c7"))

    def cancel(self):
        if self.worker:
            self.stop.setEnabled(False)
            self.worker.stop.set()
            self._message("正在停止并关闭本次开启的输出…", "#ffca88")

    @QtCore.Slot()
    def _finished(self):
        worker, self.worker = self.worker, None
        worker.wait()
        real = worker.connection is not None
        if real:
            self.runtime._io_test = None
            self.parent()._audit_event(module="I/O 测试", action="测试结束", target=worker.plan.name,
                                       result="中止" if worker.error else "成功", remark=worker.error)
        self.mode.setText(wt(("实机" if real else "模拟") + ("中止" if worker.error else "完成")))
        self._message(error_text(worker.error) or choose(f"测试完成，用时 {worker.elapsed:.3f} 秒。",
                                                        f"Test complete in {worker.elapsed:.3f} s."),
                      "#ff998e" if worker.error else "#7bdab2")
        self.tools.setEnabled(True)
        self.editor.setReadOnly(False)
        self.pane.set_busy(False)
        if real:
            for row in range(len(worker.plan.inputs)):
                self.table.takeItem(row, 3)
                self.table.cellWidget(row, 3).show()
        self.stop.setEnabled(False)
        self.validate_button.setEnabled(True)
        self.simulate.setEnabled(True)
        self.real.setEnabled(bool(self.runtime and getattr(self.runtime._io_controller, "is_open", False)))
        worker.deleteLater()
        if self.closing and (not worker.error or worker.error == "I/O 流程已停止"):
            self.reject()

    def reject(self):
        if self.worker:
            self.closing = True
            self.cancel()
        elif self._discard():
            self.debounce.stop()
            super().reject()

    def shutdown(self):
        if self.worker:
            self.worker.stop.set()
            self.worker.wait()
            if self.worker.connection:
                self.runtime._io_test = None


def open_io_test(owner):
    if not owner._require_permission("io.debug", wt("I/O 测试流程")):
        return
    from application.runtime.motion import begin_manual_motion, end_manual_motion
    reason = begin_manual_motion(owner.runtime_ctrl)
    if reason:
        W.QMessageBox.information(owner, wt("I/O 测试流程"), error_text(reason))
        return
    try:
        dialog = IOTestDialog(owner)
        try:
            dialog.exec()
        finally:
            dialog.shutdown()
            dialog.deleteLater()
    finally:
        end_manual_motion(owner.runtime_ctrl)


if __name__ == "__main__":
    import sys
    app = W.QApplication(sys.argv)
    app.setStyle("Fusion")
    window = IOTestDialog()
    app.aboutToQuit.connect(window.shutdown)
    window.show()
    sys.exit(app.exec())

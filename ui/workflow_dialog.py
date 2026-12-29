"""Edit and rehearse inspection workflows. The standalone window has no runtime."""
from __future__ import annotations

import re
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets as W

from common.app_paths import packaged_embedding_test_root
from common.safe_io import atomic_write_text
from services import inspection_workflow as workflows
from services import conveyor_workflow as belt
from ui.workflow_text import FIELDS, choose, english, ports, signal, step_text, text as wt
from ui.workflow_errors import error_text
from ui.workflow_guide import EditorPane
from ui.conveyor_preview import ConveyorPreview, mapping_labels


class _YamlColors(QtGui.QSyntaxHighlighter):
    def highlightBlock(self, text):
        if text.lstrip().startswith("#"):
            self.setFormat(0, len(text), QtGui.QColor("#8b9dac"))
            return
        offset = last = 0
        for match in re.finditer(r"[\w]+(?=:)|\bcam[1-4]\b|\b\d+\b|[\u4e00-\u9fff][\w]*", text):
            token = match.group()
            color = "#ffc97f" if token.isdigit() else "#82d8ad" if token.startswith("cam") else "#89c4ff"
            fmt = QtGui.QTextCharFormat()
            if text[match.end():].startswith(":") or token.isdigit() or token.startswith("cam"):
                fmt.setForeground(QtGui.QColor(color))
            if english() and token in FIELDS:
                fmt.setToolTip(FIELDS[token])
            offset += len(text[last:match.start()].encode("utf-16-le")) // 2
            last = match.start()
            self.setFormat(offset, len(token.encode("utf-16-le")) // 2, fmt)


def show_mapping(owner, mapping, *, live, test=False, standalone=False, conveyor=None):
    from services.workflow_io import RESERVED_INPUTS, RESERVED_OUTPUTS, TOWER_OUTPUTS
    from ui.i18n import tr, language_code
    dialog = W.QDialog(owner)
    dialog.setWindowTitle(wt("皮带线模拟点位表" if conveyor else "本机 I/O 映射" if live else "示例 I/O 映射"))
    dialog.resize(840 if english() else 680, 510)
    layout = W.QVBoxLayout(dialog)
    layout.addWidget(W.QLabel(wt("仅用于皮带线离线测试。DI11 至 DI15 为虚拟点位，不代表现场接线。" if conveyor
                              else "输出可填映射名称或点位编号（如 DO0）。有效电平沿用映射。")))
    table = W.QTableWidget(0, 5)
    table.setHorizontalHeaderLabels([wt(k) for k in ("点位", "映射名称", "面板标注", "有效电平", "流程用途")])
    table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    table.verticalHeader().hide()
    for prefix, configs, reserved in (
            ("DI", mapping.physical_inputs(), RESERVED_INPUTS),
            ("DO", (mapping.get_output(n) for n in mapping.do_names()), RESERVED_OUTPUTS)):
        for cfg in sorted(configs, key=lambda entry: entry.channel):
            name = cfg.name
            port = f"{prefix}{cfg.channel}"
            key = f"debug.io_name.{name}"
            fallback = tr(key)
            labels = mapping.panel_labels.get(port, {})
            label = labels.get(language_code()) or labels.get("zh_CN") or (fallback if fallback != key else name)
            usage = "输入" if prefix == "DI" else "输出"
            if conveyor:
                label, usage = mapping_labels(conveyor, name, port)
            elif standalone and prefix == "DO" and name in TOWER_OUTPUTS:
                usage = "仅独立试灯"
            elif name in reserved:
                usage = "系统管理"
            elif name.startswith("light_cam"):
                usage = "试灯" if test else "拍照打光"
            row = table.rowCount()
            table.insertRow(row)
            for col, value in enumerate((port, name, label, wt("高" if cfg.active_high else "低"), wt(usage))):
                table.setItem(row, col, W.QTableWidgetItem(str(value)))
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Stretch)
    layout.addWidget(table)
    dialog.exec()
    dialog.deleteLater()

class WorkflowDialog(W.QDialog):
    def __init__(self, owner=None):
        super().__init__(owner)
        self.runtime = owner.runtime_ctrl if owner else None
        self.product = Path(self.runtime._session.product_dir) if self.runtime else None
        self.active = workflows.active_source(self.product) if self.product else None
        self._belt_draft = False
        self.changed_mode = False
        self.setWindowTitle(wt("检测流程（YAML）") + ("" if self.runtime else wt(" · 离线演示")))
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.resize(1180 if english() else 1080, 740)
        self.setMinimumSize(860, 540)
        self.setStyleSheet(_STYLE)
        self.playback = QtCore.QTimer(self, interval=580)
        self.playback.timeout.connect(self._advance)
        self.debounce = QtCore.QTimer(self, interval=320, singleShot=True)
        self.debounce.timeout.connect(self.validate)
        self._build()
        self._refresh_product()
        if self.active is not None:
            self._load(self.active, "已启用的流程")
        else:
            self.load_example(False)

    @staticmethod
    def _button(row, text, handler, style=""):
        button = W.QPushButton(wt(text).replace("&", "&&"))
        button.setAutoDefault(False)
        if style:
            button.setObjectName(style)
        button.clicked.connect(handler)
        row.addWidget(button)
        return button

    def _build(self):
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        header = W.QHBoxLayout()
        layout.addLayout(header)
        header.addWidget(W.QLabel(wt("检测流程"), objectName="title"))
        header.addWidget(W.QLabel(wt("离线预演"), objectName="tag"))
        header.addStretch()
        self.product_label = W.QLabel()
        self.product_label.setTextFormat(QtCore.Qt.PlainText)
        header.addWidget(self.product_label)
        self.toolbar = W.QBoxLayout(W.QBoxLayout.LeftToRight)
        self.toolbar.setSpacing(6)
        layout.addLayout(self.toolbar)
        tools = W.QHBoxLayout()
        tools.setSpacing(6)
        self.toolbar.addLayout(tools)
        self._button(tools, "手工线检测", lambda: self.load_example(False))
        self._button(tools, "双轴定位检测", lambda: self.load_example(True))
        self._button(tools, "皮带线检测（离线）", self.load_conveyor)
        self._button(tools, "视觉与设备联动", self._io_example)
        self._button(tools, "设备动作控制", self._io_product_example)
        self._button(tools, "I/O 点位定义", self._signals)
        tools.addStretch()
        tools = W.QHBoxLayout()
        tools.setSpacing(6)
        self.toolbar.addLayout(tools)
        if self.runtime:
            self._button(tools, "按当前产品生成", self._generate)
            self.reload_button = self._button(tools, "读取已启用", self._reload)
        self._button(tools, "导入 YAML", self._import)
        self._button(tools, "另存为", self._export)

        splitter = W.QSplitter(QtCore.Qt.Horizontal)
        layout.addWidget(splitter, 1)
        left = W.QWidget()
        editor_side = W.QVBoxLayout(left)
        editor_side.setContentsMargins(0, 0, 7, 0)
        heading = W.QHBoxLayout()
        self.source = W.QLabel(objectName="subtitle")
        self.source.setTextFormat(QtCore.Qt.PlainText)
        heading.addWidget(self.source)
        heading.addStretch()
        self.cursor_status = W.QLabel(objectName="hint")
        heading.addWidget(self.cursor_status)
        editor_side.addLayout(heading)
        self.editor = W.QPlainTextEdit()
        self.editor.setLineWrapMode(W.QPlainTextEdit.NoWrap)
        self.editor.setTabStopDistance(18)
        self.indent = QtGui.QShortcut(QtGui.QKeySequence("Tab"), self.editor)
        self.indent.setContext(QtCore.Qt.WidgetShortcut)
        self.indent.activated.connect(lambda: self.editor.insertPlainText("  "))
        self.colors = _YamlColors(self.editor.document())
        self.editor.cursorPositionChanged.connect(self._cursor_moved)
        self.editor.textChanged.connect(self._edited)
        self.pane = EditorPane(editor_side, heading, self.editor, self.cursor_status)
        splitter.addWidget(left)

        right = W.QWidget()
        right.setMinimumWidth(334)
        preview = W.QVBoxLayout(right)
        preview.setContentsMargins(7, 0, 0, 0)
        preview_header = W.QHBoxLayout()
        self.plan_label = W.QLabel(wt("执行顺序"), objectName="subtitle")
        preview_header.addWidget(self.plan_label)
        preview_header.addStretch()
        self.branch = W.QComboBox()
        self.branch.addItems([wt("模拟 OK"), wt("模拟 NG")])
        self.branch.currentIndexChanged.connect(self.validate)
        preview_header.addWidget(self.branch)
        preview.addLayout(preview_header)
        self.simulated = {}
        self.input_bar = W.QWidget()
        inputs = W.QHBoxLayout(self.input_bar)
        inputs.setContentsMargins(0, 0, 0, 0)
        inputs.addWidget(W.QLabel(wt("模拟输入"), objectName="hint"))
        self.input_name = W.QComboBox()
        self.input_name.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.input_name.currentIndexChanged.connect(self._select_input)
        inputs.addWidget(self.input_name, 1)
        self.input_level = W.QComboBox()
        self.input_level.addItems([wt("有效"), wt("无效")])
        self.input_level.currentIndexChanged.connect(self._change_input)
        inputs.addWidget(self.input_level)
        self.input_bar.hide()
        preview.addWidget(self.input_bar)
        self.steps = W.QListWidget()
        if english():
            self.steps.setWordWrap(True)
            self.steps.setResizeMode(W.QListView.Adjust)
            self.steps.setTextElideMode(QtCore.Qt.ElideNone)
            self.steps.setVerticalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.steps.setSelectionMode(W.QAbstractItemView.NoSelection)
        self.steps.setFocusPolicy(QtCore.Qt.NoFocus)
        preview.addWidget(self.steps, 1)
        self.conveyor = ConveyorPreview(self, preview_header, preview)
        progress_row = W.QHBoxLayout()
        self.progress = W.QLabel(objectName="hint")
        progress_row.addWidget(self.progress)
        progress_row.addStretch()
        self.reset_button = self._button(progress_row, "重置", self._reset)
        self.step_button = self._button(progress_row, "单步", self._advance)
        self.play_button = self._button(progress_row, "自动预演", self._play, "primary")
        preview.addLayout(progress_row)
        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([575, 425])
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self.status)
        bottom = W.QHBoxLayout()
        layout.addLayout(bottom)
        if self.runtime:
            self.disable_button = self._button(bottom, "恢复原流程", lambda: self._save(False))
            self.mode_hint = W.QLabel(objectName="hint")
            self.mode_hint.setWordWrap(True)
            bottom.addWidget(self.mode_hint, 1)
        else:
            bottom.addWidget(W.QLabel(wt("仅读取示例和本地文件。预演不会访问相机、I/O、轴或生产记录。"), objectName="hint"))
            bottom.addStretch()
        self._button(bottom, "校验流程", self.validate)
        if self.runtime:
            self.apply_button = self._button(bottom, "启用到当前产品", lambda: self._save(True), "primary")
        self._button(bottom, "关闭", self.reject)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "toolbar"):
            required = sum(self.toolbar.itemAt(i).sizeHint().width() for i in range(2)) + 46
            self.toolbar.setDirection(W.QBoxLayout.TopToBottom if self.width() < required
                                      else W.QBoxLayout.LeftToRight)

    def _refresh_product(self):
        if not self.runtime:
            self.product_label.setText(wt("独立演示   /   不写入产品配置"))
            return
        enabled = self.active is not None
        self.reload_button.setEnabled(enabled)
        self.disable_button.setEnabled(enabled)
        try:
            pure = enabled and workflows.parse(self.active).io_only
        except ValueError:
            pure = False
        label = "已启用纯 I/O" if pure else "已启用 YAML" if enabled else "使用原流程"
        self.product_label.setText(f"{choose('产品', 'Product')}  {self.product.name}     /     {wt(label)}")

    def _cursor_moved(self):
        cursor = self.editor.textCursor()
        row, col = cursor.blockNumber() + 1, cursor.columnNumber() + 1
        self.cursor_status.setText(choose(f"第 {row} 行   第 {col} 列", f"Ln {row}   Col {col}"))

    def focus_timing(self, action):
        text = self.editor.toPlainText()
        try:
            span = workflows.timing_value_span(text, action)
        except ValueError:
            return  # The validator already shows the YAML error.
        if span is None:
            self._message(choose(f"当前流程已变化，找不到「{action}」。请核对结果处理。",
                                 f"{wt(action)} not found. Check result handling."), "#ffca88")
            return
        branch, start, end = span
        self.branch.setCurrentIndex(0 if branch == "OK" else 1)
        self.pane.source_mode()
        # Qt cursor offsets are UTF-16 units, including any emoji in comments.
        start, end = (len(text[:i].encode("utf-16-le")) // 2 for i in (start, end))
        cursor = self.editor.textCursor()
        cursor.setPosition(start)
        cursor.setPosition(end, QtGui.QTextCursor.KeepAnchor)
        self.editor.setTextCursor(cursor)
        self.editor.centerCursor()
        self.editor.setFocus()
        self.source.setText(f"{wt('结果处理')} → {branch} → {wt(action)}")

    def _edited(self):
        self._stop()
        self.conveyor.clear()
        self.steps.clear()
        self._reset()
        self._message("正在校验…")
        if self.runtime:
            self.apply_button.setEnabled(False)
        self.debounce.start()

    def _message(self, text, color="#a7b6c7"):
        self.status.setText(wt(text))
        self.status.setStyleSheet(f"color: {color};")

    def _discard(self):
        if not self.editor.document().isModified():
            return True
        return W.QMessageBox.question(self, wt("未保存的草稿"), wt("放弃刚才编辑的内容？"),
                                      W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No) == W.QMessageBox.Yes

    def reject(self):
        self._stop()
        if self._discard():
            self.debounce.stop()
            super().reject()

    def _load(self, source, title):
        if not self._discard():
            return
        self.simulated.clear()
        self.source.setText(wt(title))
        self.editor.setPlainText(source)
        self.editor.document().setModified(False)
        self._cursor_moved()
        self.validate()
        self.pane.preview()

    def load_example(self, axis):
        try:
            self._load(workflows.example(axis), "双轴定位检测 · 示例" if axis else "手工线检测 · 示例")
        except (OSError, ValueError) as exc:
            self._message(error_text(exc), "#ff998e")

    def load_conveyor(self):
        try:
            self._load(belt.example(), "皮带线检测（离线） · 气吹剔除")
        except (OSError, ValueError) as exc:
            self._message(error_text(exc), "#ff998e")

    def _io_product_example(self):
        from application.runtime.workflow import _mapping
        try:
            mapping = _mapping(self.runtime) if self.runtime else self._example_mapping(False)
            self._load(workflows.io_product_example(mapping), "设备动作控制 · 脚踏试灯")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._message(error_text(exc), "#ff998e")

    def _io_example(self):
        try:
            self._load(workflows.io_example(), "视觉与设备联动 · 等待到位与结果反馈")
        except (OSError, ValueError) as exc:
            self._message(error_text(exc), "#ff998e")

    @staticmethod
    def _example_mapping(axis):
        from devices.io_mapping import IoMapping
        folder = packaged_embedding_test_root(__file__) / "config" / "defaults"
        return IoMapping.from_json_file(folder / ("io_mapping_axis.json" if axis else "io_mapping.json"))

    def _signals(self):
        if self.debounce.isActive():
            self.validate()
        if self.conveyor.flow:
            flow = self.conveyor.flow
            show_mapping(self, flow.mapping, live=False, conveyor=flow)
            return
        if self._belt_draft:
            self._message("皮带线草稿尚未通过校验。请修正后再查看点位表。", "#ffca88")
            return
        try:
            if self.runtime:
                from application.runtime.workflow import _mapping
                mapping = _mapping(self.runtime)
            else:
                try:
                    axis = workflows.parse(self.editor.toPlainText()).motion_mode == "servo"
                except ValueError:
                    axis = False
                mapping = self._example_mapping(axis)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._message(error_text(exc), "#ff998e")
            return
        show_mapping(self, mapping, live=bool(self.runtime), test=self.branch.isHidden())

    def _select_input(self, *_):
        name = self.input_name.currentData()
        with QtCore.QSignalBlocker(self.input_level):
            self.input_level.setCurrentIndex(0 if self.simulated.get(name, True) else 1)

    def _change_input(self, index):
        self.simulated[self.input_name.currentData()] = index == 0
        self.validate()

    def _sync_inputs(self, names):
        previous = self.input_name.currentData()
        self.simulated = {k: self.simulated.get(k, True) for k in names}
        with QtCore.QSignalBlocker(self.input_name):
            self.input_name.clear()
            for name in names:
                self.input_name.addItem(signal(name), name)
            if previous in names:
                self.input_name.setCurrentIndex(self.input_name.findData(previous))
        self._select_input()
        self.input_bar.setVisible(bool(names))

    def _generate(self):
        from application.runtime.workflow import generate_for_product
        try:
            self._load(generate_for_product(self.runtime), "当前产品草稿")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self._message(error_text(exc), "#ff998e")

    def _reload(self):
        self._load(self.active, "已启用的流程")

    def _import(self):
        history = self.product / "workflow_history" if self.product else None
        filename, _ = W.QFileDialog.getOpenFileName(
            self, wt("导入流程草稿"), str(history) if history and history.is_dir() else "", "YAML (*.yaml *.yml)")
        if filename:
            try:
                raw = workflows.read_text(Path(filename))
                source = workflows.product_source(raw)
                self._load(source, Path(filename).name + (wt(" · 已添加脚踏触发") if source != raw else ""))
            except (OSError, ValueError) as exc:
                self._message(error_text(exc), "#ff998e")

    def _export(self):
        name = wt("皮带线测试草稿.yaml" if self.conveyor.flow else "检测流程草稿.yaml")
        filename, _ = W.QFileDialog.getSaveFileName(self, wt("另存草稿"), name, "YAML (*.yaml *.yml)")
        if not filename:
            return
        path = Path(filename).resolve()
        defaults = packaged_embedding_test_root(__file__) / "config" / "defaults"
        if (path.suffix.lower() not in (".yaml", ".yml") or path.is_relative_to(defaults.resolve())
                or ".qr_session" in (part.lower() for part in path.parts)
                or (self.product and path.is_relative_to(self.product.parent.resolve()))):
            W.QMessageBox.warning(self, wt("另存草稿"), wt("请将 .yaml 草稿保存到产品和默认配置目录之外，例如桌面。"))
            return
        try:
            atomic_write_text(path, self.editor.toPlainText())
            self.editor.document().setModified(False)
            self.source.setText(path.name)
            self._message(choose(f"已另存草稿到 {path}，未启用。", f"Draft saved to {path}. Not active."))
        except OSError as exc:
            self._message(error_text(exc), "#ff998e")

    def validate(self):
        self.debounce.stop()
        self._stop()
        self.conveyor.clear()
        self.steps.clear()
        self.plan_label.setText(wt("执行顺序"))
        self.branch.show()
        if self.runtime:
            self.apply_button.setEnabled(False)
        try:
            source = workflows.product_source(self.editor.toPlainText())
            workflow = workflows.parse_for_editor(source)
            self._belt_draft = isinstance(workflow, belt.ConveyorWorkflow)
            if self._belt_draft:
                self.conveyor.show_flow(workflow)
                return None
        except ValueError as exc:
            self._belt_draft = "皮带工位" in self.editor.toPlainText()
            self.input_bar.hide()
            self._message(error_text(exc), "#ff998e")
            self._reset()
            return None
        finally:
            if self.runtime:
                self.disable_button.setEnabled(self.active is not None and not self._belt_draft)
                self.mode_hint.setText(wt("皮带线仅离线测试，不修改当前产品。" if self._belt_draft
                                       else "预演不操作设备。纯 I/O 在运行界面等待触发。"))
        preview = {}
        self.branch.setVisible(not workflow.io_only)
        if workflow.io_only:
            self.plan_label.setText(wt("纯 I/O · 执行顺序"))
        self._sync_inputs(workflow.program.inputs())
        self._message("格式校验通过。修改通道顺序或信号时长后，右侧会自动更新。", "#7bdab2")
        if not self.runtime and workflow.io_only:
            try:
                workflow.bind(self._example_mapping(False), "legacy")
                self._message("纯 I/O 预演。每次触发只执行一轮，不拍照、不移动轴。", "#7bdab2")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._message(wt("仅显示步骤，示例映射校验未通过。") + error_text(exc), "#ffca88")
        elif not self.runtime and (workflow.has_actions or not workflow.axis):
            from common.camera_roles import camera_index_for_role
            from services.workflow_io import Signals
            try:
                signals = Signals(self._example_mapping(workflow.motion_mode == "servo"), workflow.program.aliases)
                if not workflow.axis:
                    signals.trigger(workflow)
                lights = [] if workflow.axis else [(r, camera_index_for_role(r)) for r in workflow.roles]
                signals.bind(workflow.program, lights)
                if workflow.has_actions:
                    self._message("示例映射校验通过。切换模拟输入可查看条件分支和超时处理。", "#7bdab2")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._message(wt("仅显示步骤，示例映射校验未通过。") + error_text(exc), "#ffca88")
        if self.runtime:
            from application.runtime.workflow import product_preview
            try:
                preview = product_preview(self.runtime, workflow)
                self.apply_button.setEnabled(self.active is None or source != self.active.replace("\r\n", "\n"))
                tip = ("轴为模拟模式，正式检测仍会使用相机和 I/O。" if workflow.motion_mode == "simulation"
                       else "正式运行时还会检查设备就绪状态。")
                if workflow.io_only:
                    tip = choose(f"进入运行界面后由 {workflow.trigger} {workflow.edge} 触发一轮，不拍照、不移动轴、不判 OK/NG。",
                                 f"Run screen: {signal(workflow.trigger)} · {wt(workflow.edge)}. "
                                 "One I/O cycle, no capture, motion or OK/NG result.")
                self._message(wt("产品配置校验通过。") + wt(tip), "#7bdab2")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                hint = " 请核对「I/O 点位定义」，或载入「设备动作控制」。" if workflow.io_only else ""
                self._message(wt("仅可预演示例，无法启用。") + error_text(exc) + wt(hint), "#ffca88")
                self.plan_label.setText(wt("示例顺序"))
        steps = workflow.preview(self.branch.currentIndex() == 0, inputs=self.simulated, **preview)
        self.show_steps(steps)
        return workflow

    def show_steps(self, steps):
        for number, step in enumerate(steps, 1):
            step = step_text(step)
            item = W.QListWidgetItem(f"{number:02d}     {step}")
            item.setToolTip(step)
            self.steps.addItem(item)
        self._reset()

    def _stop(self):
        self.playback.stop()
        self.play_button.setText(wt("自动预演"))

    def _reset(self):
        self._stop()
        self.position = 0
        self.progress.setText(f"0 / {self.steps.count()}")
        self.steps.setCurrentRow(-1, QtCore.QItemSelectionModel.Clear)
        self.steps.scrollToTop()
        for row in range(self.steps.count()):
            item = self.steps.item(row)
            item.setForeground(QtGui.QBrush())
        for button in (self.play_button, self.step_button, self.reset_button):
            button.setEnabled(bool(self.steps.count()))

    def _advance(self):
        count = self.steps.count()
        if not count:
            return
        if self.position == count:
            self._reset()
        if self.position:
            last = self.steps.item(self.position - 1)
            last.setForeground(QtGui.QColor("#78d7b3"))
        item = self.steps.item(self.position)
        self.steps.setCurrentRow(self.position, QtCore.QItemSelectionModel.ClearAndSelect)
        self.steps.scrollToItem(item)
        self.position += 1
        self.progress.setText(f"{self.position} / {count}")
        if self.position == count:
            self._stop()
            self.progress.setText(wt("预演完成"))

    def _play(self):
        if self.playback.isActive():
            self._stop()
            return
        if self.position == self.steps.count():
            self._reset()
        self.play_button.setText(wt("暂停"))
        self.playback.start()
        self._advance()

    def _save(self, enable):
        self._stop()
        if self._belt_draft:
            return
        source = self.editor.toPlainText() if enable else None
        action = "启用 YAML 检测流程" if enable else "恢复原流程"
        workflow = self.validate() if enable else None
        if enable and (not workflow or not self.apply_button.isEnabled()):
            return
        if enable and workflow.io_only:
            source = workflows.product_source(source)
            action = "启用纯 I/O 流程"
        if not self.parent()._require_permission("io.debug", wt(action)):
            return
        prompt = (f"为产品 {self.product.name} {action}？\n下一次正式检测生效，原有 YAML 将存入历史目录。"
                  "\n此操作不改接线、轴参数或示教点。")
        if english():
            prompt = (f"{wt(action)} for product {self.product.name}?\n"
                      "Effective on the next inspection. The previous YAML will be archived.\n"
                      "Wiring, axis settings and taught positions will not change.")
        if enable and workflow.io_only:
            from application.runtime.workflow import _mapping
            try:
                trigger, plan = workflow.bind(_mapping(self.runtime), self.runtime.io_profile)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self._message(error_text(exc), "#ff998e")
                return
            polarity = "高" if trigger.active_high else "低"
            prompt = (f"为产品 {self.product.name} 启用纯 I/O 流程？\n"
                      f"运行界面每次收到 DI{trigger.channel} {trigger.name}（{polarity}电平有效）"
                      f"{workflow.edge} 时执行一轮。\n不会拍照、移动轴或生成检测结果。"
                      "\n请核对接线、有效电平和允许通电时长。\n" + ports(plan))
            if english():
                prompt = (f"Enable I/O-only workflow for product {self.product.name}?\n"
                          f"One cycle per {wt(workflow.edge).lower()} on DI{trigger.channel} {trigger.name} "
                          f"(active {wt(polarity).lower()}) on the Run screen.\n"
                          "No capture, axis motion or inspection results.\n"
                          "Check wiring, polarity and permitted on-time.\n" + ports(plan))
        elif enable and workflow.has_actions:
            prompt += choose("\n正式检测将执行配置的 I/O 动作，请核对点位、极性和外接设备。模拟输入不会保存。",
                             "\nProduction will use real I/O. Check ports, polarity and attached devices. "
                             "Simulated inputs will not be saved.")
        if W.QMessageBox.question(self, wt(action), prompt, W.QMessageBox.Yes | W.QMessageBox.No,
                                  W.QMessageBox.No) != W.QMessageBox.Yes:
            return
        try:
            if self.product != Path(self.runtime._session.product_dir):
                raise ValueError("当前产品已变化，请重新打开窗口")
            if enable and (not self.validate() or not self.apply_button.isEnabled()):
                return
            if enable and workflow.io_only and workflow.bind(_mapping(self.runtime), self.runtime.io_profile) != (trigger, plan):
                raise ValueError("点位已变化，请重新确认")
            backup = workflows.save_product(self.product, source, self.active)
        except (ValueError, OSError) as exc:
            W.QMessageBox.warning(self, wt(action), error_text(exc))
            return
        try:
            was_pure = self.active is not None and workflows.parse(self.active).io_only
        except ValueError:
            was_pure = False
        if was_pure or (enable and workflow.io_only):
            self.changed_mode = True
        self.active = source
        self._refresh_product()
        self.source.setText(wt("已启用的流程" if enable else "未启用的草稿"))
        if enable:
            if source != self.editor.toPlainText():
                self.editor.setPlainText(source)
            self.editor.document().setModified(False)
        self.validate()
        done = choose(f"已{action}。", "Workflow enabled." if enable else "Original workflow restored.")
        if backup:
            done += choose("上一版已存入 ", " Previous version saved in ") + f"workflow_history/{backup.name}"
        self._message(done, "#7bdab2")
        self.parent()._audit_event(module="检测流程", action=action, target=str(self.product / workflows.FILENAME),
                                   remark=str(backup or ""))


def open_workflow(owner, *, focus_action=None):
    if not owner._require_permission("io.debug", wt("检测流程（YAML）")):
        return
    from application.runtime.motion import begin_manual_motion, end_manual_motion
    runtime = owner.runtime_ctrl
    reason = begin_manual_motion(runtime)
    if reason:
        W.QMessageBox.information(owner, wt("检测流程"), error_text(reason))
        return
    dialog = None
    try:
        dialog = WorkflowDialog(owner)
        if focus_action and dialog.active is not None:
            dialog.focus_timing(focus_action)
        dialog.exec()
        dialog.deleteLater()
    except (OSError, ValueError) as exc:
        W.QMessageBox.warning(owner, wt("无法读取产品流程"), error_text(exc))
    finally:
        end_manual_motion(runtime)
    if dialog and dialog.changed_mode:
        from application.runtime.product_io import disarm, selected
        disarm(runtime)
        runtime._stop_di_poller()
        try:
            if not selected(runtime) and runtime._runner is not None:
                runtime._start_di_poller_if_available()
            if runtime._axis_runtime_workspace:
                owner._switch_workspace("runtime")
        except (OSError, ValueError) as exc:
            W.QMessageBox.warning(owner, wt("流程已保存，监听未启动"), error_text(exc))


_STYLE = """
QDialog {background: #22272f;}
QDialog, QLabel, QPushButton, QComboBox, QListWidget, QTableWidget {
    color: #e4eaf1; font: 14px "Microsoft YaHei UI"; }
QLabel {background: transparent; border: none;}
QLabel#title {font-size: 22px; font-weight: 600;}
QLabel#subtitle {font-size: 15px; font-weight: 600; min-height: 34px;}
QLabel#hint {color: #a2afbf; font-size: 13px;}
QLabel#tag {background: #193e39; color: #8be1c3; border-radius: 4px; padding: 4px 9px;}
QSplitter::handle {background: #35404e;}
QPushButton, QComboBox {
    background: #343d49; border: 1px solid #465462; border-radius: 5px; padding: 6px 13px;}
QLineEdit, QSpinBox {
    background:#181e26; border:1px solid #465462; border-radius:4px; color:#e4eaf1;
    font:14px "Microsoft YaHei UI"; padding:6px;}
QPushButton:hover, QComboBox:hover {border-color: #8fc6ff; background: #3a495a;}
QPushButton:pressed {background: #25405d;}
QPushButton#primary {background: #2467ad; border-color: #3a7dc1; color: white;}
QPushButton#primary:hover {background: #3079c5;}
QPushButton:disabled, QPushButton#primary:disabled {background:#2b323b; border-color: #39424c; color:#818d9a;}
QHeaderView::section {background:#343d49; color:#e4eaf1; padding:6px; border:0;}
QTableWidget {gridline-color:#384350;}
QPlainTextEdit, QListWidget, QTableWidget, QComboBox QAbstractItemView {
    background: #181e26; border: 1px solid #384350; color: #dce5ef; border-radius: 6px;
    padding: 8px; selection-background-color: #235886;}
QPlainTextEdit {font: 15px "Microsoft YaHei UI"; padding: 12px;}
QPlainTextEdit:focus {border-color: #4784be;}
QListWidget::item {border-radius: 4px; padding: 6px 8px;}
QListWidget::item:selected {background: #225580; color: #ffffff;}
QScrollBar:vertical {background: #181e26; width: 10px; margin: 0;}
QScrollBar::handle:vertical {background: #495b70; border-radius: 4px; min-height: 24px;}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {height: 0;}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {background: none;}
"""


if __name__ == "__main__":
    import sys
    app = W.QApplication(sys.argv)
    app.setStyle("Fusion")
    window = WorkflowDialog()
    if "--conveyor" in sys.argv:
        window.load_conveyor()
    window.show()
    sys.exit(app.exec())

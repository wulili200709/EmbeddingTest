"""Edit and rehearse inspection workflows. The standalone window has no runtime."""
from __future__ import annotations

import re
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets as W

from common.app_paths import packaged_embedding_test_root
from common.safe_io import atomic_write_text
from services import inspection_workflow as workflows


class _YamlColors(QtGui.QSyntaxHighlighter):
    def highlightBlock(self, text):
        if text.lstrip().startswith("#"):
            self.setFormat(0, len(text), QtGui.QColor("#8b9dac"))
            return
        for match in re.finditer(r"[\w]+(?=:)|\bcam[1-4]\b|\b\d+\b", text):
            token = match.group()
            color = "#ffc97f" if token.isdigit() else "#82d8ad" if token.startswith("cam") else "#89c4ff"
            self.setFormat(match.start(), len(token), QtGui.QColor(color))


def show_mapping(owner, mapping, *, live, test=False, standalone=False):
    from services.workflow_io import RESERVED_INPUTS, RESERVED_OUTPUTS, TOWER_OUTPUTS
    from ui.i18n import tr, language_code
    dialog = W.QDialog(owner)
    dialog.setWindowTitle("本机 I/O 映射" if live else "示例 I/O 映射")
    dialog.resize(680, 510)
    layout = W.QVBoxLayout(dialog)
    layout.addWidget(W.QLabel("输出可填映射名称或点位编号（如 DO0）。有效电平沿用映射。"))
    table = W.QTableWidget(0, 5)
    table.setHorizontalHeaderLabels(["点位", "映射名称", "面板标注", "有效电平", "流程用途"])
    table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    table.verticalHeader().hide()
    for prefix, names, channel, reserved in (
            ("DI", mapping.di_names(), mapping.get_input, RESERVED_INPUTS),
            ("DO", mapping.do_names(), mapping.get_output, RESERVED_OUTPUTS)):
        for name in sorted(names, key=lambda key: channel(key).channel):
            cfg = channel(name)
            port = f"{prefix}{cfg.channel}"
            key = f"debug.io_name.{name}"
            fallback = tr(key)
            labels = mapping.panel_labels.get(port, {})
            label = labels.get(language_code()) or labels.get("zh_CN") or (fallback if fallback != key else name)
            usage = "输入" if prefix == "DI" else "输出"
            if standalone and prefix == "DO" and name in TOWER_OUTPUTS:
                usage = "仅独立试灯"
            elif name in reserved:
                usage = "系统管理"
            elif name.startswith("light_cam"):
                usage = "试灯" if test else "拍照打光"
            row = table.rowCount()
            table.insertRow(row)
            for col, value in enumerate((port, name, label, "高" if cfg.active_high else "低", usage)):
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
        self.changed_mode = False
        self.setWindowTitle("检测流程（YAML）" + ("" if self.runtime else " · 离线演示"))
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.resize(1080, 740)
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
        button = W.QPushButton(text)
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
        header.addWidget(W.QLabel("检测流程", objectName="title"))
        header.addWidget(W.QLabel("离线预演", objectName="tag"))
        header.addStretch()
        self.product_label = W.QLabel()
        self.product_label.setTextFormat(QtCore.Qt.PlainText)
        header.addWidget(self.product_label)
        tools = W.QHBoxLayout()
        layout.addLayout(tools)
        self._button(tools, "普通检测示例", lambda: self.load_example(False))
        self._button(tools, "双轴检测示例", lambda: self.load_example(True))
        self._button(tools, "检测 + I/O", self._io_example)
        self._button(tools, "纯 I/O 示例", self._io_product_example)
        self._button(tools, "点位表", self._signals)
        if self.runtime:
            self._button(tools, "按当前产品生成", self._generate)
            self.reload_button = self._button(tools, "读取已启用", self._reload)
        tools.addStretch()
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
        editor_side.addWidget(self.editor, 1)
        splitter.addWidget(left)

        right = W.QWidget()
        right.setMinimumWidth(334)
        preview = W.QVBoxLayout(right)
        preview.setContentsMargins(7, 0, 0, 0)
        preview_header = W.QHBoxLayout()
        self.plan_label = W.QLabel("执行顺序", objectName="subtitle")
        preview_header.addWidget(self.plan_label)
        preview_header.addStretch()
        self.branch = W.QComboBox()
        self.branch.addItems(["模拟 OK", "模拟 NG"])
        self.branch.currentIndexChanged.connect(self.validate)
        preview_header.addWidget(self.branch)
        preview.addLayout(preview_header)
        self.simulated = {}
        self.input_bar = W.QWidget()
        inputs = W.QHBoxLayout(self.input_bar)
        inputs.setContentsMargins(0, 0, 0, 0)
        inputs.addWidget(W.QLabel("模拟输入", objectName="hint"))
        self.input_name = W.QComboBox()
        self.input_name.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.input_name.currentTextChanged.connect(self._select_input)
        inputs.addWidget(self.input_name, 1)
        self.input_level = W.QComboBox()
        self.input_level.addItems(["有效", "无效"])
        self.input_level.currentIndexChanged.connect(self._change_input)
        inputs.addWidget(self.input_level)
        self.input_bar.hide()
        preview.addWidget(self.input_bar)
        self.steps = W.QListWidget()
        self.steps.setSelectionMode(W.QAbstractItemView.NoSelection)
        self.steps.setFocusPolicy(QtCore.Qt.NoFocus)
        preview.addWidget(self.steps, 1)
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
            bottom.addWidget(W.QLabel("预演不操作设备。纯 I/O 在运行界面等待触发。", objectName="hint"))
        else:
            bottom.addWidget(W.QLabel("仅读取示例和本地文件。预演不会访问相机、I/O、轴或生产记录。", objectName="hint"))
        bottom.addStretch()
        self._button(bottom, "校验流程", self.validate)
        if self.runtime:
            self.apply_button = self._button(bottom, "启用到当前产品", lambda: self._save(True), "primary")
        self._button(bottom, "关闭", self.reject)

    def _refresh_product(self):
        if not self.runtime:
            self.product_label.setText("独立演示   /   不写入产品配置")
            return
        enabled = self.active is not None
        self.reload_button.setEnabled(enabled)
        self.disable_button.setEnabled(enabled)
        try:
            pure = enabled and workflows.parse(self.active).io_only
        except ValueError:
            pure = False
        label = "已启用纯 I/O" if pure else "已启用 YAML" if enabled else "使用原流程"
        self.product_label.setText(f"产品  {self.product.name}     /     {label}")

    def _cursor_moved(self):
        cursor = self.editor.textCursor()
        self.cursor_status.setText(f"第 {cursor.blockNumber() + 1} 行   第 {cursor.columnNumber() + 1} 列")

    def focus_timing(self, action):
        text = self.editor.toPlainText()
        try:
            span = workflows.timing_value_span(text, action)
        except ValueError:
            return  # The validator already shows the YAML error.
        if span is None:
            self._message(f"当前流程已变化，找不到「{action}」。请核对结果处理。", "#ffca88")
            return
        branch, start, end = span
        self.branch.setCurrentIndex(0 if branch == "OK" else 1)
        # Qt cursor offsets are UTF-16 units, including any emoji in comments.
        start, end = (len(text[:i].encode("utf-16-le")) // 2 for i in (start, end))
        cursor = self.editor.textCursor()
        cursor.setPosition(start)
        cursor.setPosition(end, QtGui.QTextCursor.KeepAnchor)
        self.editor.setTextCursor(cursor)
        self.editor.centerCursor()
        self.editor.setFocus()
        self.source.setText(f"结果处理 → {branch} → {action}")

    def _edited(self):
        self._stop()
        self.steps.clear()
        self._reset()
        self._message("正在校验…")
        if self.runtime:
            self.apply_button.setEnabled(False)
        self.debounce.start()

    def _message(self, text, color="#a7b6c7"):
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {color};")

    def _discard(self):
        if not self.editor.document().isModified():
            return True
        return W.QMessageBox.question(self, "未保存的草稿", "放弃刚才编辑的内容？",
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
        self.source.setText(title)
        self.editor.setPlainText(source)
        self.editor.document().setModified(False)
        self._cursor_moved()
        self.validate()

    def load_example(self, axis):
        try:
            self._load(workflows.example(axis), "双轴检测设备配置示例" if axis else "普通检测设备配置示例")
        except (OSError, ValueError) as exc:
            self._message(str(exc), "#ff998e")

    def _io_product_example(self):
        from application.runtime.workflow import _mapping
        try:
            mapping = _mapping(self.runtime) if self.runtime else self._example_mapping(False)
            self._load(workflows.io_product_example(mapping), "纯 I/O · 脚踏试灯")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._message(str(exc), "#ff998e")

    def _io_example(self):
        try:
            self._load(workflows.io_example(), "等待到位与结果反馈示例")
        except (OSError, ValueError) as exc:
            self._message(str(exc), "#ff998e")

    @staticmethod
    def _example_mapping(axis):
        from devices.io_mapping import IoMapping
        folder = packaged_embedding_test_root(__file__) / "config" / "defaults"
        return IoMapping.from_json_file(folder / ("io_mapping_axis.json" if axis else "io_mapping.json"))

    def _signals(self):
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
            self._message(str(exc), "#ff998e")
            return
        show_mapping(self, mapping, live=bool(self.runtime), test=self.branch.isHidden())

    def _select_input(self, name):
        with QtCore.QSignalBlocker(self.input_level):
            self.input_level.setCurrentIndex(0 if self.simulated.get(name, True) else 1)

    def _change_input(self, index):
        self.simulated[self.input_name.currentText()] = index == 0
        self.validate()

    def _sync_inputs(self, names):
        previous = self.input_name.currentText()
        self.simulated = {k: self.simulated.get(k, True) for k in names}
        with QtCore.QSignalBlocker(self.input_name):
            self.input_name.clear()
            self.input_name.addItems(list(names))
            if previous in names:
                self.input_name.setCurrentText(previous)
        self._select_input(self.input_name.currentText())
        self.input_bar.setVisible(bool(names))

    def _generate(self):
        from application.runtime.workflow import generate_for_product
        try:
            self._load(generate_for_product(self.runtime), "当前产品草稿")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self._message(str(exc), "#ff998e")

    def _reload(self):
        self._load(self.active, "已启用的流程")

    def _import(self):
        history = self.product / "workflow_history" if self.product else None
        filename, _ = W.QFileDialog.getOpenFileName(
            self, "导入流程草稿", str(history) if history and history.is_dir() else "", "YAML (*.yaml *.yml)")
        if filename:
            try:
                raw = workflows.read_text(Path(filename))
                source = workflows.product_source(raw)
                self._load(source, Path(filename).name + (" · 已添加脚踏触发" if source != raw else ""))
            except (OSError, ValueError) as exc:
                self._message(str(exc), "#ff998e")

    def _export(self):
        filename, _ = W.QFileDialog.getSaveFileName(self, "另存草稿", "检测流程草稿.yaml", "YAML (*.yaml *.yml)")
        if not filename:
            return
        path = Path(filename).resolve()
        defaults = packaged_embedding_test_root(__file__) / "config" / "defaults"
        if (path.suffix.lower() not in (".yaml", ".yml") or path.is_relative_to(defaults.resolve())
                or ".qr_session" in (part.lower() for part in path.parts)
                or (self.product and path.is_relative_to(self.product.parent.resolve()))):
            W.QMessageBox.warning(self, "另存草稿", "请将 .yaml 草稿保存到产品和默认配置目录之外，例如桌面。")
            return
        try:
            atomic_write_text(path, self.editor.toPlainText())
            self.editor.document().setModified(False)
            self.source.setText(path.name)
            self._message(f"已另存草稿到 {path}，未启用。")
        except OSError as exc:
            self._message(str(exc), "#ff998e")

    def validate(self):
        self.debounce.stop()
        self._stop()
        self.steps.clear()
        self.plan_label.setText("执行顺序")
        self.branch.show()
        if self.runtime:
            self.apply_button.setEnabled(False)
        try:
            source = workflows.product_source(self.editor.toPlainText())
            workflow = workflows.parse(source)
        except ValueError as exc:
            self.input_bar.hide()
            self._message(str(exc), "#ff998e")
            self._reset()
            return None
        preview = {}
        self.branch.setVisible(not workflow.io_only)
        if workflow.io_only:
            self.plan_label.setText("纯 I/O · 执行顺序")
        self._sync_inputs(workflow.program.inputs())
        self._message("格式校验通过。修改通道顺序或信号时长后，右侧会自动更新。", "#7bdab2")
        if not self.runtime and workflow.io_only:
            try:
                workflow.bind(self._example_mapping(False), "legacy")
                self._message("纯 I/O 预演。每次触发只执行一轮，不拍照、不移动轴。", "#7bdab2")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._message(f"仅显示步骤，示例映射校验未通过。{exc}", "#ffca88")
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
                self._message(f"仅显示步骤，示例映射校验未通过。{exc}", "#ffca88")
        if self.runtime:
            from application.runtime.workflow import product_preview
            try:
                preview = product_preview(self.runtime, workflow)
                self.apply_button.setEnabled(self.active is None or source != self.active.replace("\r\n", "\n"))
                tip = ("轴为模拟模式，正式检测仍会使用相机和 I/O。" if workflow.motion_mode == "simulation"
                       else "正式运行时还会检查设备就绪状态。")
                if workflow.io_only:
                    tip = f"进入运行界面后由 {workflow.trigger} {workflow.edge} 触发一轮，不拍照、不移动轴、不判 OK/NG。"
                self._message("产品配置校验通过。" + tip, "#7bdab2")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                hint = " 请核对点位表，或载入「纯 I/O 示例」。" if workflow.io_only else ""
                self._message(f"仅可预演示例，无法启用。{exc}{hint}", "#ffca88")
                self.plan_label.setText("示例顺序")
        steps = workflow.preview(self.branch.currentIndex() == 0, inputs=self.simulated, **preview)
        for number, step in enumerate(steps, 1):
            item = W.QListWidgetItem(f"{number:02d}     {step}")
            item.setToolTip(step)
            self.steps.addItem(item)
        self._reset()
        return workflow

    def _stop(self):
        self.playback.stop()
        self.play_button.setText("自动预演")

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
            self.progress.setText("预演完成")

    def _play(self):
        if self.playback.isActive():
            self._stop()
            return
        if self.position == self.steps.count():
            self._reset()
        self.play_button.setText("暂停")
        self.playback.start()
        self._advance()

    def _save(self, enable):
        self._stop()
        source = self.editor.toPlainText() if enable else None
        action = "启用 YAML 检测流程" if enable else "恢复原流程"
        workflow = self.validate() if enable else None
        if enable and (not workflow or not self.apply_button.isEnabled()):
            return
        if enable and workflow.io_only:
            source = workflows.product_source(source)
            action = "启用纯 I/O 流程"
        if not self.parent()._require_permission("io.debug", action):
            return
        prompt = (f"为产品 {self.product.name} {action}？\n下一次正式检测生效，原有 YAML 将存入历史目录。"
                  "\n此操作不改接线、轴参数或示教点。")
        if enable and workflow.io_only:
            from application.runtime.workflow import _mapping
            try:
                trigger, plan = workflow.bind(_mapping(self.runtime), self.runtime.io_profile)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self._message(str(exc), "#ff998e")
                return
            polarity = "高" if trigger.active_high else "低"
            prompt = (f"为产品 {self.product.name} 启用纯 I/O 流程？\n"
                      f"运行界面每次收到 DI{trigger.channel} {trigger.name}（{polarity}电平有效）"
                      f"{workflow.edge} 时执行一轮。\n不会拍照、移动轴或生成检测结果。"
                      "\n请核对接线、有效电平和允许通电时长。\n" + "\n".join(plan.ports()))
        elif enable and workflow.has_actions:
            prompt += "\n正式检测将执行配置的 I/O 动作，请核对点位、极性和外接设备。模拟输入不会保存。"
        if W.QMessageBox.question(self, action, prompt, W.QMessageBox.Yes | W.QMessageBox.No,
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
            W.QMessageBox.warning(self, action, str(exc))
            return
        try:
            was_pure = self.active is not None and workflows.parse(self.active).io_only
        except ValueError:
            was_pure = False
        if was_pure or (enable and workflow.io_only):
            self.changed_mode = True
        self.active = source
        self._refresh_product()
        self.source.setText("已启用的流程" if enable else "未启用的草稿")
        if enable:
            if source != self.editor.toPlainText():
                self.editor.setPlainText(source)
            self.editor.document().setModified(False)
        self.validate()
        self._message(f"已{action}。" + (f"上一版已存入 workflow_history/{backup.name}" if backup else ""), "#7bdab2")
        self.parent()._audit_event(module="检测流程", action=action, target=str(self.product / workflows.FILENAME),
                                   remark=str(backup or ""))


def open_workflow(owner, *, focus_action=None):
    if not owner._require_permission("io.debug", "检测流程（YAML）"):
        return
    from application.runtime.motion import begin_manual_motion, end_manual_motion
    runtime = owner.runtime_ctrl
    reason = begin_manual_motion(runtime)
    if reason:
        W.QMessageBox.information(owner, "检测流程", reason)
        return
    dialog = None
    try:
        dialog = WorkflowDialog(owner)
        if focus_action and dialog.active is not None:
            dialog.focus_timing(focus_action)
        dialog.exec()
        dialog.deleteLater()
    except (OSError, ValueError) as exc:
        W.QMessageBox.warning(owner, "无法读取产品流程", str(exc))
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
            W.QMessageBox.warning(owner, "流程已保存，监听未启动", str(exc))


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
    window.show()
    sys.exit(app.exec())

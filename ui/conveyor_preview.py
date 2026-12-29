"""Conveyor-specific controls embedded in the existing workflow editor."""
from PySide6 import QtCore, QtGui, QtWidgets as W

from ui import conveyor_text as display
from ui.workflow_text import choose, english, text as wt
from ui.workflow_errors import error_text
from services import conveyor_workflow as belt
from services.conveyor_rehearsal import ConveyorBench, scenarios
from services.inspection_workflow import _load


def mapping_labels(flow, name, port):
    if name in flow.stations:
        point = flow.stations[name]
        return display.label(point.label), wt(point.action)
    if name == belt.VALVE:
        return display.label(flow.valve_label), display.label("NG 气吹")
    fixed = {
        "start_button": "启动按钮", "stop_button": "停止按钮", "safety_ok": "安全许可",
        "door_closed": "下门关闭", "door_upper_closed": "上门关闭", "conveyor_run": "皮带运行",
        "tower_red": "红灯", "tower_green": "绿灯", "tower_blue": "蓝灯",
        "button_blue": "蓝色按钮灯", "button_red": "红色按钮灯", "button_green": "绿色按钮灯",
        "buzzer": "蜂鸣器",
    }
    if name in fixed:
        return display.label(fixed[name]), display.label("控制器管理")
    if name.startswith("virtual_in_"):
        return display.label("虚拟输入"), display.label("仅模拟")
    return display.label("备用"), display.label("可添加确认点" if port.startswith("DI") else "未使用")


class AddPointDialog(W.QDialog):
    def __init__(self, parent, flow):
        super().__init__(parent)
        self.setWindowTitle(wt("添加到位确认点 · 仅模拟"))
        self.resize(640 if english() else 530, 350)
        layout = W.QFormLayout(self)
        layout.setVerticalSpacing(12)
        self.port = W.QComboBox()
        for entry in flow.free_inputs():
            port = f"DI{entry.channel}"
            kind = "虚拟" if entry.name.startswith("virtual_") else "备用"
            desc = choose(f"{kind}输入 · {'高' if entry.active_high else '低'}有效",
                          f"{'Virtual' if kind == '虚拟' else 'Spare'} input · active {'high' if entry.active_high else 'low'}")
            self.port.addItem(f"{port}  {desc}", port)
        self.name = W.QLineEdit(choose("中间光电", "Sensor") + self.port.currentData()[2:])
        self.name.setMaxLength(24)
        self.port.currentIndexChanged.connect(self.default_name)
        self.target = W.QComboBox()
        self.target.addItem(wt("拍照后 → 剔除位前（所有产品）"), belt.REJECT)
        self.target.addItem(wt("分流后 → 良品出口前（仅良品）"), belt.GOOD)
        self.edge = W.QComboBox()
        for edge in ("变为有效", "变为无效"):
            self.edge.addItem(wt(edge), edge)
        self.timeout = W.QSpinBox()
        self.timeout.setRange(flow.config.debounce_ms + 1, flow.config.front_to_reject_max_run_ms - 1)
        self.timeout.setValue(1200)
        self.timeout.setSuffix(" ms")
        self.target.currentIndexChanged.connect(lambda index: self.timeout.setMaximum(
            (flow.config.good_outlet_arrival_max_run_ms if index else flow.config.front_to_reject_max_run_ms) - 1))
        self.checks = W.QLineEdit(wt("确认产品是否经过该处，再对照光电指示灯和板卡输入。"))
        self.checks.setCursorPosition(0)
        self.checks.setToolTip(self.checks.text())
        self.checks.textChanged.connect(self.checks.setToolTip)
        self.checks.setMaxLength(120)
        for caption, widget in (("输入点位", self.port), ("名称", self.name), ("安装位置", self.target),
                                ("触发方式", self.edge), ("从上一点运行超时", self.timeout), ("排查提示", self.checks)):
            layout.addRow(wt(caption), widget)
        self.error = W.QLabel()
        self.error.setStyleSheet("color: #ffab90")
        self.error.setTextFormat(QtCore.Qt.PlainText)
        self.error.setWordWrap(True)
        layout.addRow(self.error)
        buttons = W.QDialogButtonBox()
        buttons.addButton(wt("添加到草稿"), W.QDialogButtonBox.AcceptRole)
        buttons.addButton(wt("取消"), W.QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def default_name(self):
        if not self.name.isModified():
            self.name.setText(choose("中间光电", "Sensor") + self.port.currentData()[2:])

    def accept(self):
        try:
            self.updated = belt.add_checkpoint(
                self.parent().editor.toPlainText(), label=self.name.text().strip(),
                port=self.port.currentData(), target=self.target.currentData(),
                edge=self.edge.currentData(), timeout=self.timeout.value(), checks=self.checks.text().strip())
        except ValueError as exc:
            self.error.setText(error_text(exc))
            return
        super().accept()


class ConveyorPreview:
    def __init__(self, dialog, header, layout):
        self.dialog = dialog
        self.flow = None
        self.case = W.QComboBox()
        self.case.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.case.setMinimumContentsLength(10)
        self.case.currentIndexChanged.connect(dialog.validate)
        header.addWidget(self.case, 1)
        self.add_button = dialog._button(header, "添加点位", self.add_point)
        self.box = W.QWidget()
        panel = W.QVBoxLayout(self.box)
        panel.setContentsMargins(0, 0, 0, 0)
        row = W.QHBoxLayout()
        self.alarm = W.QLabel()
        self.alarm.setTextFormat(QtCore.Qt.PlainText)
        self.alarm.setWordWrap(True)
        self.alarm.setStyleSheet("color:#ffca88; font-weight:600")
        row.addWidget(self.alarm, 1)
        self.locate = dialog._button(row, "定位 YAML", self.focus_fault)
        panel.addLayout(row)
        self.details = W.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setStyleSheet("background:#292722; border:1px solid #695235; color:#ffdfb5;"
                                   "padding:6px; font-size:14px")
        self.details.setMaximumHeight(182 if english() else 146)
        panel.addWidget(self.details)
        layout.addWidget(self.box)
        self.clear()

    def clear(self):
        self.flow = None
        self.fault = None
        self.case.hide()
        self.add_button.hide()
        self.box.hide()

    def show_flow(self, flow):
        self.flow = flow
        window = self.dialog
        window.branch.hide()
        window.input_bar.hide()
        window.plan_label.setText(wt("模拟场景"))
        self.add_button.setEnabled(bool(flow.free_inputs()))
        self.add_button.show()
        with QtCore.QSignalBlocker(self.case):
            previous = self.case.currentData()
            self.case.clear()
            for key, title in scenarios(flow).items():
                self.case.addItem(display.scenario(flow, key, title), key)
            self.case.setCurrentIndex(max(0, self.case.findData(previous)))
        self.case.show()
        steps, self.fault = ConveyorBench(flow).run(self.case.currentData())
        window.show_steps([display.trace(line) for line in steps])
        window._message("皮带线校验通过。仅模拟信号和检测结果，可另存草稿，不启用到生产产品。", "#7bdab2")
        if self.fault:
            self.alarm.setText(display.alarm_title(self.fault.title))
            self.details.setPlainText(display.alarm_details(self.fault.details))
            self.locate.setEnabled(bool(self.fault.location))
            self.box.show()
            window._message(choose(f"模拟报警  {self.fault.code}   ·   右侧显示排查方法，可定位 YAML 修改提示。",
                                   f"Simulated alarm  {self.fault.code}   ·   See checks at right or select Find in YAML."),
                            "#ffca88")

    def add_point(self):
        if not self.flow or not self.flow.free_inputs():
            return
        self.dialog._stop()
        form = AddPointDialog(self.dialog, self.flow)
        if form.exec():
            cursor = self.dialog.editor.textCursor()
            cursor.select(QtGui.QTextCursor.Document)
            cursor.insertText(form.updated)
            with QtCore.QSignalBlocker(self.case):
                self.case.setCurrentIndex(0)
            self.dialog.validate()
            self.focus(form.name.text().strip(), point=True)
        form.deleteLater()

    def focus_fault(self):
        if self.fault:
            self.focus(self.fault.location, point=self.fault.code.startswith("CHECKPOINT_"))

    def focus(self, key, *, point):
        self.dialog._stop()
        self.dialog.pane.source_mode()
        editor = self.dialog.editor
        source = editor.toPlainText()
        fields = {key.value: obj for key, obj in _load(source, nodes=True).value}
        if point:
            node = next(step for step in fields["检测流程"].value
                        if any(k.value == "信号" and v.value == key for k, v in step.value))
        else:
            node = next(k for k, v in fields["异常处理"].value if k.value == key)
        cursor = editor.textCursor()
        cursor.setPosition(len(source[:node.start_mark.index].encode("utf-16-le")) // 2)
        cursor.select(QtGui.QTextCursor.LineUnderCursor)
        editor.setTextCursor(cursor)
        editor.centerCursor()
        editor.setFocus()

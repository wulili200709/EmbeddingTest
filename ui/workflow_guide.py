"""Read-only English companion to the original editable YAML document."""
import re

from PySide6 import QtGui, QtWidgets as W

from services.inspection_workflow import MAX_BYTES, _load
from ui.conveyor_text import label
from ui.workflow_text import FIELDS, english


_EXAMPLES = {
    "普通检测机": "Manual inspection station",
    "普通三相机检测机": "Three-camera manual station",
    "双轴视觉检测机": "Dual-axis inspection station",
    "模拟双轴检测机": "Simulated dual-axis station",
    "皮带线气吹检测": "Conveyor with air reject",
    "到位确认与结果反馈": "Part detection and result feedback",
    "双灯依次点亮": "Two lights in sequence",
    "按拍照检测的行序执行，每个启用通道恰好出现一次。":
        "Capture in the order shown. Include each enabled channel once.",
    "灯光和蜂鸣器时长的单位为毫秒。": "Light and buzzer durations are in milliseconds.",
    "按通道顺序遍历当前产品启用的通道，示教位置沿用产品设置。":
        "Use enabled channels in order and the product’s taught positions.",
    "普通单通道示例。启用前请核对本机接线，别名只在本流程中有效。":
        "One channel. Check wiring. Aliases apply only to this workflow.",
    "切到运行界面后，踩一次脚踏执行一轮。时间单位为毫秒。":
        "On the Run screen, press the pedal once per cycle. Times in ms.",
    "未找到成对的示例输出，以下为同一盏灯亮两次。": "No output pair found. Flash one light twice.",
    "离线测试。按“添加点位”插入确认信号，右侧可模拟该点漏触发。":
        "Use Add point to insert a checkpoint and simulate a missed signal.",
    "电平取自皮带线点位表。DI0、DI1 为低有效。": "Conveyor I/O mapping. DI0 and DI1 are active low.",
    "按物料经过顺序排列。各件独立跟踪，按进料顺序分流。":
        "Track each part separately and divert in arrival order.",
    "可改成“逐件确认”，要求 DI8 逐件触发": "Per-part confirmation requires a DI8 pulse for each reject.",
    "修改排查文字不会改变停机和清线条件。": "Editing checks does not affect stop or purge conditions.",
    "时间单位为毫秒。脉冲结束后自动关闭。": "Times in ms. Outputs turn off automatically after pulses.",
    "测试灯右侧可以填写映射名称，也可以填写已映射的输出编号，例如 DO0。":
        "Use a mapped output name or port (e.g. DO0) for the test light.",
    "模拟运行时，可在右侧切换输入状态。": "Toggle inputs on the right during simulation.",
}


def _translated_scalars(node):
    if node.id == "scalar":
        value = node.value
        display = _EXAMPLES.get(value) or FIELDS.get(value) or label(value)
        if value != display:
            yield node.start_mark.index, node.end_mark.index, display
    elif node.id == "mapping":
        for key, child in node.value:
            yield from _translated_scalars(key)
            yield from _translated_scalars(child)
    else:
        for child in node.value:
            yield from _translated_scalars(child)


def english_guide(source):
    """Translate complete known scalars only. Keep original line order, IDs and custom values."""
    root = _load(source, nodes=True)
    if root is None:
        return source
    chunks, start = [], 0
    for left, right, value in _translated_scalars(root):
        chunks.extend((source[start:left], value))
        start = right
    chunks.append(source[start:])
    def comment(match):
        return match[1] + _EXAMPLES.get(match[2], match[2])
    return re.sub(r"(#\s*)([^\n]+)", comment, "".join(chunks))


class _GuideColors(QtGui.QSyntaxHighlighter):
    def highlightBlock(self, line):
        if line.lstrip().startswith("#"):
            self.setFormat(0, len(line), QtGui.QColor("#98acbd"))
            return
        for match in re.finditer(r"(?:^|[{,])\s*(?:- )?([A-Za-z][\w /()-]*):|\b(\d+)\b", line):
            group = match.lastindex
            self.setFormat(match.start(group), len(match[group]), QtGui.QColor("#89c4ff" if group == 1 else "#ffc97f"))


class EditorPane:
    """The editor owns all edits, validation, export and activation, in either language."""
    def __init__(self, layout, heading, editor, cursor_status=None):
        self.editor = editor
        self.cursor_status = cursor_status
        self.guide = None
        if not english():
            layout.addWidget(editor, 1)
            return
        self.read_only = W.QLabel("Read-only", objectName="hint")
        heading.addWidget(self.read_only)
        self.button = W.QPushButton()
        self.button.setAutoDefault(False)
        self.button.clicked.connect(self.toggle)
        heading.addWidget(self.button)
        self.stack = W.QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.stack.addWidget(editor)
        self.guide = W.QPlainTextEdit()
        self.guide.setReadOnly(True)
        self.guide.setToolTip("English reference only. Editing, saving and activation use the original YAML.")
        self.colors = _GuideColors(self.guide.document())
        self.stack.addWidget(self.guide)
        self.source_mode()
        editor.textChanged.connect(self.source_mode)

    def set_busy(self, busy):
        if self.guide is not None:
            self.button.setEnabled(not busy)

    def source_mode(self):
        if self.guide is not None:
            self.stack.setCurrentWidget(self.editor)
            self.read_only.hide()
            if self.cursor_status is not None:
                self.cursor_status.show()
            self.button.setText("English view")
            self.button.setToolTip("Read-only English reference. Hover over YAML fields for hints.")

    def preview(self):
        if self.guide is None:
            return
        source = self.editor.toPlainText()
        if not source or len(source) > MAX_BYTES:
            return
        try:
            translated = english_guide(source)
        except (ValueError, RecursionError):
            self.source_mode()
            return
        self.guide.setPlainText(translated)
        self.stack.setCurrentWidget(self.guide)
        self.read_only.show()
        if self.cursor_status is not None:
            self.cursor_status.hide()
        self.button.setText("Edit YAML")
        self.button.setToolTip("Open the original YAML for editing.")

    def toggle(self):
        if self.stack.currentWidget() is self.guide:
            self.source_mode()
            self.editor.setFocus()
        else:
            self.preview()

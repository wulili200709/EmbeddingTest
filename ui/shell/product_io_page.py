"""Runtime view without inspection canvases, OK/NG or camera controls."""
from PySide6 import QtCore, QtWidgets as W

from application.runtime import product_io


class ProductIOPage(W.QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.job = None
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(14)
        head = W.QHBoxLayout()
        layout.addLayout(head)
        self.title = W.QLabel("纯 I/O")
        self.title.setTextFormat(QtCore.Qt.PlainText)
        self.title.setStyleSheet("font-size:20px;font-weight:600")
        head.addWidget(self.title, 1)
        self.restart = W.QPushButton("重新监听")
        self.restart.clicked.connect(lambda: owner._switch_workspace("runtime"))
        head.addWidget(self.restart)
        self.stop = W.QPushButton("停止运行并取消监听")
        self.stop.setStyleSheet("QPushButton:enabled {background:#a03737;color:white;padding:8px 14px}")
        self.stop.clicked.connect(lambda: product_io.disarm(owner.runtime_ctrl))
        head.addWidget(self.stop)
        self.status = W.QLabel()
        self.status.setTextFormat(QtCore.Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.ports = W.QLabel()
        self.ports.setTextFormat(QtCore.Qt.PlainText)
        self.ports.setWordWrap(True)
        layout.addWidget(self.ports)
        layout.addWidget(W.QLabel("执行日志    ·    仅执行 I/O 动作，不拍照、不移动轴、不生成检测结果"))
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setStyleSheet("font-size:15px;padding:12px")
        layout.addWidget(self.log, 1)
        layout.addWidget(W.QLabel("每次触发执行一轮。运行中收到的触发会忽略，切回调试界面会停止监听。"))

    def display(self, text, error=False):
        self.status.setText(text)
        color = "#ffab8c" if error else "#85debc"
        self.status.setStyleSheet(f"color:{color};font-size:17px;font-weight:600")

    def enter(self):
        rt = self.owner.runtime_ctrl
        try:
            selection = product_io.selected(rt)
            if selection is None:
                product_io.disarm(rt)
                return False
            if self.job is not None and self.job is rt._product_io and rt._busy:
                return True
            self.log.clear()
            self.title.setText(f"订单号  {selection[0].name}    ·    纯 I/O    /    {selection[2].name}")
            self.ports.clear()
            if not self.owner._has_permission("runtime.run"):
                raise RuntimeError("当前用户没有运行权限")
            self.job = product_io.arm(rt, selection)
            trigger = self.job.trigger
            ports = [f"DI{trigger.channel}   {trigger.name}   {self.job.workflow.edge}", *self.job.plan.ports()]
            self.ports.setText("      |      ".join(ports))
            label = "脚踏" if trigger.name == "foot_switch" else trigger.name
            self.display(f"等待{label}触发" + ("，须满足面板安全条件" if rt.io_profile == "axis" else ""))
            self.restart.setEnabled(False)
            self.stop.setEnabled(True)
        except Exception as exc:
            product_io.disarm(rt)
            self.job = None
            self.ports.clear()
            self.display(f"未启动监听，{exc}", True)
            self.restart.setEnabled(True)
            self.stop.setEnabled(False)
        return True

    @QtCore.Slot(object, str, str, str)
    def update_job(self, job, kind, message, stamp):
        if job is not self.job:
            return
        self.log.appendPlainText(f"{stamp}    {message}")
        if kind == "error":
            self.restart.setEnabled(True)
        if kind == "stopped":
            self.job = None
            self.restart.setEnabled(True)
            self.stop.setEnabled(False)
        if kind != "step":
            self.display(message, kind in ("error", "stopped"))

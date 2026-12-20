"""Operator-reviewed alarm reset followed by a separately confirmed return to park."""
from concurrent.futures import ThreadPoolExecutor

from PySide6 import QtCore, QtWidgets as W

from application.runtime.axis_recovery import AxisRecovery
from application.runtime.motion import begin_manual_motion, end_manual_motion


class AxisRecoveryDialog(W.QDialog):
    def __init__(self, owner, recovery, executor):
        super().__init__(owner)
        self.recovery = recovery
        self.executor = executor
        self.future = None
        self.phase = "read"
        self.setWindowTitle("双轴安全复位")
        self.setMinimumWidth(560)
        self.setStyleSheet("""
            QDialog {background:#232a31}
            QLabel, QCheckBox, QPushButton {color:#e5ecf2; font:14px "Microsoft YaHei UI"}
            QLabel, QCheckBox {background:transparent}
            QCheckBox {spacing:8px}
            QCheckBox::indicator {width:16px;height:16px}
            QCheckBox::indicator:unchecked {border:1px solid #97b6d0;border-radius:3px;background:#17212a}
            QLabel#heading {font-size:19px;font-weight:600}
            QLabel#coordinates {background:#17212a;border-radius:5px;padding:12px;color:#a7d7ff}
            QPushButton {border:1px solid #516071;border-radius:4px;padding:8px 16px;background:#35414c}
            QPushButton#confirm:enabled {background:#2269ad}
            QPushButton#stop {background:#963834}
            QPushButton:disabled {color:#8996a2;background:#2d353e}
        """)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        self.heading = W.QLabel("读取双轴状态", objectName="heading")
        layout.addWidget(self.heading)
        self.coordinates = W.QLabel(objectName="coordinates")
        self.coordinates.hide()
        self.status = W.QLabel("正在核对安全输入、驱动器和当前产品的避让点…")
        self.status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        for label in (self.coordinates, self.status):
            label.setTextFormat(QtCore.Qt.PlainText)
            label.setWordWrap(True)
            layout.addWidget(label)
        hint = W.QLabel("请先按现场规程完成安全复位。清警不会启动运动，回位不拍照、不续跑检测。")
        hint.setStyleSheet("color:#afbbc7")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.check = W.QCheckBox()
        self.check.hide()
        layout.addWidget(self.check)
        row = W.QHBoxLayout()
        layout.addLayout(row)
        self.stop = W.QPushButton("停止", objectName="stop")
        self.stop.clicked.connect(self.cancel)
        self.stop.hide()
        row.addWidget(self.stop)
        row.addStretch()
        self.dismiss = W.QPushButton("取消")
        self.dismiss.clicked.connect(self.reject)
        self.confirm = W.QPushButton(objectName="confirm")
        self.confirm.hide()
        self.confirm.clicked.connect(self.advance)
        self.check.toggled.connect(self.confirm.setEnabled)
        for button in (self.dismiss, self.confirm):
            row.addWidget(button)
        for button in (self.dismiss, self.confirm, self.stop):
            button.setAutoDefault(False)
        self.timer = QtCore.QTimer(self, interval=60)
        self.timer.timeout.connect(self.poll)

    def submit(self, operation):
        self.check.setChecked(False)
        self.check.hide()
        self.confirm.setEnabled(False)
        self.confirm.hide()
        self.stop.setVisible(self.phase == "move")
        self.dismiss.setVisible(self.phase != "move")
        self.future = self.executor.submit(operation)
        self.timer.start()

    def ask(self, check, button):
        self.check.setText(check)
        self.check.show()
        self.confirm.setText(button)
        self.confirm.show()
        self.confirm.setEnabled(False)
        self.adjustSize()

    def advance(self):
        if self.future or not self.check.isChecked():
            return
        if self.phase == "review":
            self.phase = "reset"
            self.status.setText("正在核对两轴并读回复位结果…")
            self.submit(self.recovery.acknowledge)
        elif self.phase == "ready":
            if not self.parent()._require_permission("runtime.run", "双轴移到避让点"):
                return
            self.phase = "move"
            self.heading.setText("双轴回位中")
            self.status.setText("正在复核状态并返回避让点，请保持运动区域无人。")
            self.submit(self.recovery.park)

    def cancel(self):
        self.recovery.cancel()
        self.stop.setEnabled(False)
        self.dismiss.setEnabled(False)
        self.status.setText("已请求停止，等待驱动器操作结束…")

    def reject(self):
        if self.future is not None:
            self.cancel()
            return
        super().reject()

    def poll(self):
        if self.future is None or not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        try:
            result = future.result()
            if self.recovery.cancelled.is_set() and not self.recovery.completed:
                raise InterruptedError("操作已取消，请重新核对")
            if self.phase == "read":
                start, target, alarm = result
                self.coordinates.setText(
                    f"订单号  {self.recovery.product.name}     ·     当前位置  →  上下料避让点\n"
                    f"轴 1     {start[0]}  →  {target[0]}          轴 2     {start[1]}  →  {target[1]}")
                self.coordinates.show()
                self.heading.setText("1 / 2    核对状态与清警")
                self.status.setText(alarm)
                self.phase = "review"
                self.ask("已排除故障，机构可靠固定，人员已离开运动区域",
                         "确认清除报警" if self.recovery.review else "确认并复核两轴")
                return
            if self.phase == "reset":
                self.heading.setText("2 / 2    确认返回避让点")
                self.status.setText("两轴已静止且无报警。点击回位后将按设备参数从当前位置直接移到上方坐标。")
                self.phase = "ready"
                self.ask("已核对目标、两轴运动路径及负载，确认区域无人且无干涉", "确认移到避让点")
                return
            self.heading.setText("已回到避让点")
            self.status.setText("位置复核通过，已下发抱闸并断开通讯。关闭窗口后需重新触发检测。")
            self.status.setStyleSheet("color:#80dabc")
        except Exception as exc:
            self.heading.setText("复位未完成")
            self.status.setStyleSheet("color:#ffab94")
            self.status.setText(str(exc))
            self.recovery.log(f"复位未完成，{exc}")
            if self.phase == "move":
                self.recovery.report("error", detail=str(exc))
        self.phase = "finished"
        self.dismiss.setText("关闭")
        self.dismiss.setEnabled(True)
        self.dismiss.show()
        self.stop.hide()
        self.adjustSize()


def open_axis_recovery(owner):
    if not owner._require_permission("io.debug", "双轴安全复位"):
        return
    rt = owner.runtime_ctrl
    if not rt._axis_runtime_workspace or rt.io_profile != "axis" or rt._axis_panel is None:
        W.QMessageBox.information(owner, "双轴安全复位", "请在运行界面确认双轴 I/O 已连接。")
        return
    reason = begin_manual_motion(rt)
    if reason:
        W.QMessageBox.information(owner, "双轴安全复位", reason)
        return
    try:
        recovery = AxisRecovery(rt)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="axis-recovery") as executor:
            dialog = AxisRecoveryDialog(owner, recovery, executor)
            try:
                dialog.submit(recovery.read)
                dialog.exec()
            finally:
                if dialog.future is not None:
                    recovery.cancel()
                executor.submit(recovery.close).result()
                dialog.deleteLater()
    except Exception as exc:
        W.QMessageBox.warning(owner, "双轴安全复位", str(exc))
    finally:
        end_manual_motion(rt)

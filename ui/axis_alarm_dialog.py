"""Operator reset from the run workspace. No automatic cycle or motion commands."""
from concurrent.futures import ThreadPoolExecutor

from PySide6 import QtCore, QtWidgets

from application.runtime.motion import (
    begin_manual_motion, check_safety_inputs, end_manual_motion, motion_for_runtime,
    settings_for_runtime,
)
from services.manual_motion import NoAlarmToClear


class AxisAlarmDialog(QtWidgets.QDialog):
    def __init__(self, owner, motion, executor):
        super().__init__(owner)
        self.runtime = owner.runtime_ctrl
        self.motion = motion
        self.executor = executor
        self.review = self.future = None
        self.setWindowTitle("双轴 · 清除报警")
        self.setMinimumWidth(520)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(14)
        self.status = QtWidgets.QLabel("正在读取两轴报警…")
        self.status.setTextFormat(QtCore.Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        layout.addWidget(QtWidgets.QLabel("清警不会使能、松闸或启动检测。关闭后需重新触发。"))
        self.check = QtWidgets.QCheckBox("已排除故障，机构可靠固定，人员已离开运动区域")
        self.check.hide()
        layout.addWidget(self.check)
        row = QtWidgets.QHBoxLayout()
        row.addStretch()
        self.confirm = QtWidgets.QPushButton("确认清除全部报警")
        self.confirm.setEnabled(False)
        self.confirm.setAutoDefault(False)
        self.confirm.clicked.connect(self.reset)
        self.check.toggled.connect(self.confirm.setEnabled)
        row.addWidget(self.confirm)
        self.dismiss = QtWidgets.QPushButton("取消")
        self.dismiss.setDefault(True)
        self.dismiss.clicked.connect(self.reject)
        row.addWidget(self.dismiss)
        layout.addLayout(row)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self.poll)

    def log(self, message):
        self.runtime.logAppended.emit(f"[双轴] 运行页清警 · {message}")

    def read(self, panel, axes):
        panel.release_probe()
        self.motion.connect(axes, False)
        return self.motion.review_alarm()

    def start(self, panel, axes):
        self.future = self.executor.submit(self.read, panel, axes)
        self.timer.start()

    def reset(self):
        if self.future or not self.review or not self.check.isChecked():
            return
        self.check.setEnabled(False)
        self.confirm.setEnabled(False)
        self.dismiss.setEnabled(False)
        self.status.setText("正在复核报警并读取复位结果…")
        self.log(f"已人工确认 · {self.review.description}")
        self.future = self.executor.submit(self.motion.reset_alarms, self.review)
        self.timer.start()

    def poll(self):
        if not self.future or not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        try:
            result = future.result()
            if self.review is None:
                self.review = result
                self.status.setText(f"{result.description}\n\n请先排除原因，检查机械和抱闸。")
                self.log(f"等待人工确认 · {result.description}")
                self.check.show()
                return
            message = f"{self.review.axes} 报警已清除，已读回确认。"
        except NoAlarmToClear as exc:
            message = str(exc)
        except Exception as exc:
            message = f"清警未完成 · {exc}"
        self.log(message)
        self.status.setText(message)
        self.check.hide()
        self.confirm.hide()
        self.dismiss.setEnabled(True)
        self.dismiss.setText("关闭")
        self.dismiss.setFocus()

    def done(self, result):
        if self.review is not None and self.future is not None:
            # Wait for the single write/readback to finish before releasing the panel.
            return
        self.timer.stop()
        if self.review is not None and self.check.isVisible():
            self.log("已取消，未发送复位指令")
        super().done(result)


def open_axis_alarms(owner):
    if not owner._require_permission("io.debug", "清除双轴报警"):
        return
    runtime = owner.runtime_ctrl
    panel = runtime._axis_panel
    motion = motion_for_runtime(runtime)
    if panel is None or runtime.io_profile != "axis" or not runtime._axis_runtime_workspace:
        reason = "请先在运行页连接双轴 I/O。"
    elif motion.drives or motion.fault:
        reason = "轴状态尚未确认，请先进入双轴手动调试处理。"
    else:
        reason = begin_manual_motion(runtime)
    if reason:
        QtWidgets.QMessageBox.information(owner, "清除报警", reason)
        return

    def guard(*, manual_reset):
        if runtime._axis_panel is not panel or not runtime._axis_runtime_workspace:
            raise RuntimeError("运行环境已变化，请重新核对")
        return check_safety_inputs(runtime, manual_reset=manual_reset)

    try:
        store = settings_for_runtime(runtime)
        if store.automatic_mode() != "servo":
            raise ValueError("当前产品未启用实体双轴")
        axes = store.axes()
        motion.guard = guard
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="axis-alarm") as worker:
            dialog = AxisAlarmDialog(owner, motion, worker)
            dialog.start(panel, axes)
            dialog.exec()
            dialog.deleteLater()
    except Exception as exc:
        QtWidgets.QMessageBox.warning(owner, "清除报警", str(exc))
    finally:
        try:
            motion.guard = None
            # This session only opened communication. Do not call safe_close (stop/brake).
            motion.close_connections()
        finally:
            end_manual_motion(runtime)

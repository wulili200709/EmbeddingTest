from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from common.app_paths import writable_embedding_test_root
from common.camera_roles import CAMERA_ROLES
from services.manual_motion import AxisSettings, MotionSettingsStore
from application.runtime.motion import motion_for_runtime
from ui.tool_icons import tool_icon


STYLE = """
QDialog { background:#303030; color:#e3e3e3; }
QLabel,QCheckBox,QGroupBox { color:#e3e3e3; }
QGroupBox { background:#353535; border:1px solid #505050; border-radius:7px;
 margin-top:12px; padding:16px 10px 10px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 6px; }
QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QPlainTextEdit {
 background:#292929; color:#e3e3e3; border:1px solid #555; border-radius:4px; padding:5px; }
QPushButton { background:#454545; color:#e3e3e3; border:1px solid #606060;
 border-radius:4px; padding:7px 12px; }
QPushButton:hover { background:#535353; border-color:#7da7c7; }
QPushButton:disabled { color:#777; background:#363636; border-color:#444; }
QPushButton#primary { background:#315b94; border-color:#487bb9; }
QPushButton#stop { background:#873d3d; border-color:#ba5c5c; font-weight:600; }
QTableWidget { background:#303030; color:#e3e3e3; gridline-color:#484848;
 border:1px solid #505050; selection-background-color:#3f6083; }
QTableWidget#motionPoints { outline:0; }
QTableWidget#motionPoints::item { padding:5px 8px; }
QTableWidget#motionPoints::item:selected,
QTableWidget#motionPoints::item:selected:!active {
 background:#245f98; color:#ffffff;
 border-top:1px solid #6aafea; border-bottom:1px solid #6aafea; }
QHeaderView::section { background:#3a3a3a; color:#ccc; padding:7px; border:0; }
QTabWidget::pane { border:0; } QTabBar::tab { background:#383838; color:#ccc; padding:8px 20px; }
QTabBar::tab:selected { background:#454545; color:white; border-bottom:2px solid #5999d4; }
QScrollArea#motionScroll,QWidget#motionManual { background:#303030; border:0; }
"""


class ManualMotionDialog(QtWidgets.QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.product_dir = str(owner.session.product_dir)
        self.setWindowTitle(f"双轴手动调试 · {owner.session.current_product}")
        self.setWindowIcon(tool_icon("hardware"))
        self.setStyleSheet(STYLE)
        self.resize(1040, 820)
        self.setMinimumSize(900, 680)
        self.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        self.store = MotionSettingsStore(
            writable_embedding_test_root(__file__) / "config" / "motion_axes.json", self.product_dir)
        self.motion = motion_for_runtime(owner.runtime_ctrl)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="manual-motion")
        self.future = None
        self.job = ""
        self.on_success = None
        self.pending = None
        self.closed = False
        self.closing_result = None
        self.samples = None
        self.selected_channel = ""
        self.command_buttons = []
        self.axis_inputs = []
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.tick)
        self._build()
        if self.motion.drives:
            self.mode.setCurrentIndex(0 if self.motion.simulated else 1)
        self.update_controls()
        self.timer.start()

    def button(self, text, callback, *, command=True):
        button = QtWidgets.QPushButton(text)
        button.clicked.connect(callback)
        if command:
            self.command_buttons.append(button)
        return button

    def _build(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        header = QtWidgets.QHBoxLayout()
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["离线模拟", "实体伺服"])
        header.addWidget(QtWidgets.QLabel("连接模式"))
        header.addWidget(self.mode)
        header.addStretch()
        self.connect_button = self.button("连接两轴", self.connect_axes)
        header.addWidget(self.connect_button)
        self.disconnect_button = self.button("断开连接", lambda: self.submit("断开连接", self.motion.disconnect))
        header.addWidget(self.disconnect_button)
        self.stop_button = self.button("停止双轴运动", self.stop_motion, command=False)
        self.stop_button.setObjectName("stop")
        header.addWidget(self.stop_button)
        layout.addLayout(header)
        self.notice = QtWidgets.QLabel("绝对位置示教 · 位置与速度使用驱动器原始单位")
        layout.addWidget(self.notice)
        self.confirmed = QtWidgets.QCheckBox("已核对机械行程余量、抱闸极性及现场安全条件，按低速调试")
        layout.addWidget(self.confirmed)
        auto_row = QtWidgets.QHBoxLayout()
        auto_row.addWidget(QtWidgets.QLabel("当前产品自动检测"))
        self.auto_mode = QtWidgets.QComboBox()
        self.auto_mode.setMinimumWidth(190)
        self.auto_mode.addItem("不使用轴（原流程）", "disabled")
        self.auto_mode.addItem("模拟轴定位（测试）", "simulation")
        self.auto_mode.addItem("实体双轴定位", "servo")
        try:
            self.auto_mode.setCurrentIndex(self.auto_mode.findData(self.store.automatic_mode()))
        except Exception as exc:
            self.auto_mode.setCurrentIndex(-1)
            self.notice.setText(f"产品轴配置异常：{exc}")
        auto_row.addWidget(self.auto_mode)
        auto_row.addWidget(self.button("保存产品运行方式", self.save_auto_mode))
        auto_row.addStretch()
        layout.addLayout(auto_row)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs, 1)
        manual = QtWidgets.QWidget()
        manual.setObjectName("motionManual")
        manual_layout = QtWidgets.QVBoxLayout(manual)
        cards = QtWidgets.QHBoxLayout()
        self.status_labels = []
        self.targets = []
        for index in range(2):
            card = QtWidgets.QGroupBox(f"轴 {index+1}")
            card.setMinimumHeight(235)
            grid = QtWidgets.QGridLayout(card)
            status = QtWidgets.QLabel("未连接")
            status.setWordWrap(True)
            status.setMinimumHeight(65)
            self.status_labels.append(status)
            grid.addWidget(status, 0, 0, 1, 3)
            for col, (title, action) in enumerate([
                ("伺服使能", partial(self.motion.enable, index)),
                ("解除抱闸", partial(self.motion.brake, index, True)),
                ("抱闸", partial(self.motion.brake, index, False)),
            ]):
                grid.addWidget(self.button(title, partial(self.submit, f"轴{index+1} {title}", action)), 1, col)
            target = QtWidgets.QSpinBox()
            target.setRange(-2147483647, 2147483647)
            self.targets.append(target)
            grid.addWidget(QtWidgets.QLabel("绝对目标"), 2, 0)
            grid.addWidget(target, 2, 1)
            grid.addWidget(self.button("移动到目标", partial(self.move_axis, index)), 2, 2)
            grid.addWidget(self.button("负向小步 −", partial(self.step_axis, index, -1)), 3, 0)
            grid.addWidget(self.button("正向小步 ＋", partial(self.step_axis, index, 1)), 3, 1)
            grid.addWidget(self.button("清除 STO 报警", partial(self.submit, f"轴{index+1} 清除 STO", partial(self.motion.reset_sto, index))), 3, 2)
            cards.addWidget(card)
        manual_layout.addLayout(cards)
        self.points = QtWidgets.QTableWidget(len(CAMERA_ROLES), 3)
        self.points.setObjectName("motionPoints")
        self.points.setHorizontalHeaderLabels(["检测通道", "轴1绝对位置", "轴2绝对位置"])
        self.points.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.points.verticalHeader().hide()
        self.points.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.points.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.points.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.points.setMinimumHeight(190)
        manual_layout.addWidget(self.points)
        actions = QtWidgets.QHBoxLayout()
        actions.addWidget(self.button("保存当前位置到选中通道", self.teach))
        actions.addWidget(self.button("移动到选中点", self.move_point))
        actions.addWidget(self.button("进入选中通道配置", self.edit_channel))
        manual_layout.addLayout(actions)
        hint = QtWidgets.QLabel("先保存设备参数及各启用通道的示教点；模拟点位单独保存。\n"
                               "关闭页面会自动停止、抱闸并断开；自动检测时重新连接、使能后松闸。实体自动需 DI5 / DI6 为 OK。")
        hint.setWordWrap(True)
        manual_layout.addWidget(hint)
        manual_scroll = QtWidgets.QScrollArea()
        manual_scroll.setObjectName("motionScroll")
        manual_scroll.setWidgetResizable(True)
        manual_scroll.setWidget(manual)
        self.tabs.addTab(manual_scroll, "手动调试与示教")
        settings = QtWidgets.QWidget()
        form = QtWidgets.QGridLayout(settings)
        fields = [
            ("host", "IP 地址"), ("lower", "负软限位"), ("upper", "正软限位"),
            ("step", "点动步长"), ("velocity", "速度 VE"), ("acceleration", "加速 AC"),
            ("deceleration", "减速 DE"), ("timeout", "到位超时 / 秒"),
            ("brake_wait_ms", "抱闸释放等待 / ms"),
        ]
        try:
            axes = self.store.axes(simulated=True)
        except Exception as exc:
            axes = [AxisSettings(), AxisSettings()]
            self.notice.setText(f"设备参数读取失败：{exc}")
        for index, axis in enumerate(axes):
            form.addWidget(QtWidgets.QLabel(f"轴 {index+1}"), 0, index+1)
            inputs = {}
            for row, (name, title) in enumerate(fields, 1):
                if index == 0:
                    form.addWidget(QtWidgets.QLabel(title), row, 0)
                edit = QtWidgets.QLineEdit(str(getattr(axis, name)))
                inputs[name] = edit
                form.addWidget(edit, row, index+1)
            polarity = QtWidgets.QCheckBox("输出导通时释放抱闸")
            polarity.setChecked(axis.closed_releases)
            inputs["closed_releases"] = polarity
            form.addWidget(polarity, len(fields)+1, index+1)
            self.axis_inputs.append(inputs)
        form.addWidget(self.button("保存设备参数", self.save_axes), len(fields)+2, 1, 1, 2)
        form.setRowStretch(len(fields)+3, 1)
        self.tabs.addTab(settings, "轴参数")
        self.settings_widget = settings
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        self.log.setFixedHeight(75)
        layout.addWidget(self.log)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.reload_points()
        self.points.selectRow(0)

    def log_message(self, text):
        self.log.appendPlainText(f"{datetime.now():%H:%M:%S}  {text}")
        self.owner.runtime_ctrl.logAppended.emit(f"[motion] {text}")

    def settings(self):
        axes = []
        for inputs in self.axis_inputs:
            values = {}
            for key, field in inputs.items():
                if key == "closed_releases":
                    values[key] = field.isChecked()
                elif key == "host":
                    values[key] = field.text().strip()
                elif key == "timeout":
                    values[key] = float(field.text())
                else:
                    values[key] = int(field.text())
            axis = AxisSettings(**values)
            axis.validate()
            axes.append(axis)
        return axes

    def save_axes(self):
        try:
            self.store.save_axes(self.settings(), simulated=self.mode.currentIndex() == 0)
            self.log_message("设备参数已保存")
        except Exception as exc:
            self.log_message(str(exc))

    def save_auto_mode(self):
        try:
            self.store.save_automatic_mode(self.auto_mode.currentData())
            self.log_message(f"当前产品运行方式已保存：{self.auto_mode.currentText()}")
        except Exception as exc:
            self.log_message(str(exc))

    def connect_axes(self):
        try:
            simulated = self.mode.currentIndex() == 0
            if not simulated and not self.confirmed.isChecked():
                raise ValueError("实体调试前请核对现场条件并勾选确认")
            axes = self.settings()
            self.submit("连接两轴", partial(self.motion.connect, axes, simulated))
        except Exception as exc:
            self.tabs.setCurrentIndex(1)
            self.log_message(str(exc))

    def submit(self, label, callback, on_success=None):
        if self.future is not None:
            if self.job == "读取状态" and self.pending is None:
                self.pending = (label, callback, on_success)
            return
        if self.mode.currentIndex() == 1 and not self.confirmed.isChecked():
            self.log_message("请先确认现场调试条件")
            return
        self.motion.cancel.clear()
        self.job, self.on_success = label, on_success
        self.future = self.executor.submit(callback)
        for status in self.status_labels:
            status.setText(f"正在执行 · {label}\n等待驱动器状态反馈")
        self.update_controls()

    def update_controls(self):
        busy = self.future is not None or self.closing_result is not None
        for button in self.command_buttons:
            button.setEnabled(not busy)
        connected = bool(self.motion.drives)
        self.mode.setEnabled(not connected and not busy)
        self.confirmed.setEnabled(not busy)
        self.settings_widget.setEnabled(not connected and not busy)
        self.connect_button.setEnabled(not connected and not busy)
        self.disconnect_button.setEnabled(connected and not busy)
        self.auto_mode.setEnabled(not busy)

    def stop_motion(self):
        self.pending = None
        self.motion.cancel.set()
        if self.future is None:
            # Stop may be requested even after a fault or loss of readiness.
            self.job, self.on_success = "停止双轴", None
            self.future = self.executor.submit(self.motion.stop)
        self.log_message("已请求停止双轴")
        self.update_controls()

    def tick(self):
        if self.future is not None and self.future.done():
            future, label, callback = self.future, self.job, self.on_success
            self.future = None
            try:
                result = future.result()
                if label == "读取状态":
                    self.samples = result
                    for i, sample in enumerate(result):
                        self.status_labels[i].setText(
                            f"绝对位置  {sample.ip}    编码器  {sample.ep}\n"
                            f"{'已使能' if sample.sc & 1 else '未使能'} · "
                            f"{'静止' if sample.idle else '运动中'} · "
                            f"{'释放已下发' if self.motion.released[i] else '需确认抱闸'}\n"
                            f"AL  {sample.al:08X}    SC  {sample.sc:08X}")
                else:
                    self.log_message(f"{label}完成")
                if callback:
                    callback(result)
                if label == "关闭前停止与抱闸":
                    result_code = self.closing_result
                    self.closing_result = None
                    self.done(result_code)
                    return
            except Exception as exc:
                self.samples = None
                self.log_message(f"{label}失败 · {exc}")
                if label == "关闭前停止与抱闸":
                    self.closing_result = None
                    self.selected_channel = ""
                    self.motion.cancel.clear()
                if label == "读取状态":
                    self.motion.fault = str(exc)
                    for status in self.status_labels:
                        status.setText("通讯异常 · 状态待确认")
                if label == "断开连接" and self.motion.fault:
                    answer = QtWidgets.QMessageBox.warning(
                        self, "轴状态待现场确认",
                        "通讯或停止状态尚未确认。请先现场急停并确认机构已固定。\n"
                        "现场处理完成后，是否仅关闭通讯连接？",
                        QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                        QtWidgets.QMessageBox.StandardButton.No,
                    )
                    if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                        self.motion.cancel.clear()
                        self.pending = ("关闭通讯连接", self.motion.close_connections, None)
            self.update_controls()
            if self.closing_result is not None:
                self._begin_close()
            elif self.motion.cancel.is_set() and label != "停止双轴":
                self.pending = None
                self.job, self.on_success = "停止双轴", None
                self.future = self.executor.submit(self.motion.stop)
                self.update_controls()
            elif label == "停止双轴":
                self.motion.cancel.clear()
            elif self.pending:
                pending, self.pending = self.pending, None
                self.submit(*pending)
            return
        if self.future is None and self.motion.drives and not self.motion.fault:
            self.job, self.on_success = "读取状态", None
            self.future = self.executor.submit(self.motion.snapshots)
            # Read polling is short, but mutations always wait for the same worker.

    def role(self):
        row = self.points.currentRow()
        if row < 0:
            raise ValueError("请选择一个通道点位")
        return CAMERA_ROLES[row]

    def reload_points(self):
        selected_row = self.points.currentRow()
        try:
            self.saved_points = self.store.points(self.mode.currentIndex() == 0)
        except Exception as exc:
            self.saved_points = {}
            self.log_message(f"点位配置读取失败：{exc}")
        for row, role in enumerate(CAMERA_ROLES):
            values = self.saved_points.get(role, ["未示教", "未示教"])
            for column, value in enumerate([role, *values]):
                self.points.setItem(row, column, QtWidgets.QTableWidgetItem(str(value)))
        if selected_row >= 0:
            self.points.selectRow(selected_row)

    def change_mode(self):
        self.confirmed.setChecked(False)
        try:
            axes = self.motion.axes if self.motion.drives else self.store.axes(self.mode.currentIndex() == 0)
        except Exception as exc:
            self.log_message(f"设备参数读取失败：{exc}")
            axes = [AxisSettings(), AxisSettings()]
        for inputs, axis in zip(self.axis_inputs, axes):
            for key, field in inputs.items():
                if key == "closed_releases":
                    field.setChecked(axis.closed_releases)
                else:
                    field.setText(str(getattr(axis, key)))
        self.reload_points()

    def teach(self):
        role = self.role()
        def save(positions):
            self.store.save_point(role, positions, self.mode.currentIndex() == 0)
            self.reload_points()
            self.log_message(f"{role} 已保存绝对位置 {positions}")
        self.submit(f"示教 {role}", self.motion.teach, save)

    def move_axis(self, index):
        self.submit(f"轴{index+1} 绝对移动",
                    partial(self.motion.start_move, {index: self.targets[index].value()}))

    def step_axis(self, index, direction):
        self.submit(f"轴{index+1} 小步移动", partial(self.motion.step, index, direction))

    def move_point(self):
        role = self.role()
        point = self.saved_points.get(role)
        if point is None:
            self.log_message(f"{role} 尚未示教")
            return
        self.submit(f"移动到 {role}", partial(self.motion.start_move, dict(enumerate(point))))

    def edit_channel(self):
        role = self.role()
        if role not in self.owner.tool_page.configured_camera_roles():
            self.log_message(f"请先在当前产品相机采集方案中启用 {role}")
            return
        self.selected_channel = role
        self.accept()

    def done(self, result):
        if self.future is not None or self.motion.drives:
            self.closing_result = result
            self.pending = None
            self.motion.cancel.set()
            self.log_message("正在停止双轴、抱闸并断开，完成后自动关闭页面")
            if self.future is None:
                self._begin_close()
            self.update_controls()
            return
        if not self.closed:
            self.timer.stop()
            self.executor.shutdown(wait=False)
            self.closed = True
        super().done(result)

    def _begin_close(self):
        self.pending = None
        self.job, self.on_success = "关闭前停止与抱闸", None
        self.future = self.executor.submit(self.motion.safe_close)
        self.update_controls()

    def closeEvent(self, event):
        event.ignore()
        self.done(0)


def open_manual_motion(owner):
    if not owner._require_permission("io.debug", "双轴手动调试"):
        return
    runtime = owner.runtime_ctrl
    with runtime._trigger_lock:
        future = runtime._trigger_future
        if runtime._busy or runtime._di_poller is not None or (future is not None and not future.done()):
            QtWidgets.QMessageBox.information(owner, "双轴手动调试", "请先停止运行监控，并等待本轮检测完成")
            return
        runtime._manual_motion_active = True
    try:
        dialog = ManualMotionDialog(owner)
        dialog.exec()
        if dialog.selected_channel:
            owner._switch_workspace("debug")
            owner.tool_page._set_current_camera_role(dialog.selected_channel)
    finally:
        runtime._manual_motion_active = False

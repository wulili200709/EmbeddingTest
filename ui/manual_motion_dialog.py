from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from common.app_paths import writable_embedding_test_root
from common.camera_roles import CAMERA_ROLES
from devices.m56_servo import ALARM_WITH_DETAIL, alarm_hint
from services.manual_motion import AxisSettings, MotionSettingsStore, NoAlarmToClear, axis_problem
from application.runtime.motion import begin_manual_motion, end_manual_motion, motion_for_runtime
from services.automatic_motion import MotionProgress
from ui.manual_motion_preview import MotionPreviewPane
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
QWidget#motionManual QPushButton { padding:6px 5px; }
QPushButton:checked { background:#315b94; border-color:#5999d4; color:white; }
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
        available = owner.screen().availableGeometry()
        self.resize(min(1320, available.width() - 40), min(900, available.height() - 60))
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
        self.last_arrival = None
        self.alarm_review = None
        self.reset_buttons = []
        self.reported_alarms = [None, None]
        self.selected_channel = ""
        self.command_buttons = []
        self.axis_inputs = []
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.tick)
        self._build()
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
        self.mode.setCurrentIndex(0 if self.motion.drives and self.motion.simulated else 1)
        header.addWidget(QtWidgets.QLabel("连接模式"))
        header.addWidget(self.mode)
        header.addStretch()
        self.connect_button = self.button("连接两轴", self.connect_axes)
        header.addWidget(self.connect_button)
        self.disconnect_button = self.button("断开连接", lambda: self.submit("断开连接", self.motion.disconnect))
        header.addWidget(self.disconnect_button)
        self.reset_all = self.button("清除全部报警", partial(self.request_alarm, None))
        self.reset_all.setAutoDefault(False)
        header.addWidget(self.reset_all)
        self.stop_button = self.button("停止双轴运动", self.stop_motion, command=False)
        self.stop_button.setObjectName("stop")
        header.addWidget(self.stop_button)
        layout.addLayout(header)
        self.notice = QtWidgets.QLabel("手动调试期间暂停自动触发 · 位置与速度使用驱动器原始单位")
        layout.addWidget(self.notice)
        self.alarm_banner = QtWidgets.QLabel()
        self.alarm_banner.setWordWrap(True)
        self.alarm_banner.setStyleSheet("background:#4e302e; color:#ffdfdc; padding:7px; border-radius:4px")
        self.alarm_banner.hide()
        layout.addWidget(self.alarm_banner)
        self.alarm_box = QtWidgets.QFrame()
        self.alarm_box.setStyleSheet("QFrame { background:#493720; color:#ffdf9d; }")
        alarm_layout = QtWidgets.QGridLayout(self.alarm_box)
        self.alarm_text = QtWidgets.QLabel()
        self.alarm_text.setWordWrap(True)
        self.alarm_confirm = QtWidgets.QCheckBox("已排除故障，机构可靠固定，人员已离开运动区域")
        self.reset_accept = self.button("确认清除", self.confirm_alarm, command=False)
        self.reset_cancel = self.button("取消", self.cancel_alarm, command=False)
        self.reset_accept.setAutoDefault(False)
        self.reset_cancel.setAutoDefault(False)
        self.alarm_confirm.toggled.connect(self.reset_accept.setEnabled)
        alarm_layout.addWidget(self.alarm_text, 0, 0, 1, 3)
        alarm_layout.addWidget(self.alarm_confirm, 1, 0)
        alarm_layout.addWidget(self.reset_accept, 1, 1)
        alarm_layout.addWidget(self.reset_cancel, 1, 2)
        layout.addWidget(self.alarm_box)
        self.alarm_box.hide()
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
        manual_layout.setContentsMargins(0, 0, 4, 0)
        cards = QtWidgets.QHBoxLayout()
        self.status_labels = []
        self.targets = []
        for index in range(2):
            card = QtWidgets.QGroupBox(f"轴 {index+1}")
            card.setMinimumHeight(218)
            grid = QtWidgets.QGridLayout(card)
            grid.setContentsMargins(4, 4, 4, 4)
            grid.setColumnMinimumWidth(1, 102)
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
            target.setMinimumWidth(102)
            target.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            self.targets.append(target)
            grid.addWidget(QtWidgets.QLabel("绝对目标"), 2, 0)
            grid.addWidget(target, 2, 1)
            grid.addWidget(self.button("移动到目标", partial(self.move_axis, index)), 2, 2)
            grid.addWidget(self.button("负向小步 −", partial(self.step_axis, index, -1)), 3, 0)
            grid.addWidget(self.button("正向小步 ＋", partial(self.step_axis, index, 1)), 3, 1)
            reset = self.button("清除报警", partial(self.request_alarm, index))
            reset.setToolTip(f"核对轴{index+1}的全部当前报警，确认后仅复位该轴")
            reset.setAutoDefault(False)
            self.reset_buttons.append(reset)
            grid.addWidget(reset, 3, 2)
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
        self.points.setMinimumHeight(158)
        self.points.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Ignored)
        manual_layout.addWidget(self.points, 1)
        actions = QtWidgets.QHBoxLayout()
        actions.addWidget(self.button("保存当前位置到选中通道", self.teach))
        actions.addWidget(self.button("移动到选中点", self.move_point))
        actions.addWidget(self.button("进入选中通道配置", self.edit_channel))
        manual_layout.addLayout(actions)
        park = QtWidgets.QHBoxLayout()
        self.park_label = QtWidgets.QLabel()
        self.park_label.setWordWrap(True)
        self.park_label.setStyleSheet("color:#b5d9ff;font-weight:600")
        park.addWidget(self.park_label, 1)
        self.teach_park_button = self.button("示教避让点", self.teach_park)
        self.move_park_button = self.button("移到避让点", self.move_park)
        self.park_enabled = QtWidgets.QCheckBox("检测后返回")
        self.park_enabled.setToolTip("按当前产品和连接模式保存。全部检测点完成后返回，不拍照。")
        self.park_enabled.clicked.connect(self.toggle_park)
        park.addWidget(self.teach_park_button)
        park.addWidget(self.move_park_button)
        park.addWidget(self.park_enabled)
        manual_layout.addLayout(park)
        hint = QtWidgets.QLabel("请分别保存设备参数和各通道示教点。模拟点位单独保存。\n"
                               "关闭时双轴停止、抱闸并断开，相机和 I/O 保持连接。急停解除后先复位。")
        hint.setWordWrap(True)
        manual_layout.addWidget(hint)
        manual_scroll = QtWidgets.QScrollArea()
        manual_scroll.setObjectName("motionScroll")
        manual_scroll.setWidgetResizable(True)
        manual_scroll.setWidget(manual)
        self.preview = MotionPreviewPane(self.owner, self.log_message, self.product_dir)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        manual_scroll.setMinimumWidth(550)
        self.preview.setMinimumWidth(300)
        split.addWidget(manual_scroll)
        split.addWidget(self.preview)
        split.setStretchFactor(1, 1)
        split.setSizes([665, 570])
        self.tabs.addTab(split, "手动调试与示教")
        settings = QtWidgets.QWidget()
        form = QtWidgets.QGridLayout(settings)
        fields = [
            ("host", "IP 地址"), ("lower", "负软限位"), ("upper", "正软限位"),
            ("step", "点动步长"), ("velocity", "速度 VE"), ("acceleration", "加速 AC"),
            ("deceleration", "减速 DE"), ("timeout", "到位超时 / 秒"),
            ("brake_wait_ms", "抱闸释放等待 / ms"),
        ]
        try:
            axes = self._axes_for_mode()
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
        self.log.setFixedHeight(54)
        layout.addWidget(self.log)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.points.selectionModel().currentRowChanged.connect(self._preview_channel)
        self.tabs.currentChanged.connect(self._preview_channel)
        self.reload_points()
        preview = self.preview.session
        active = preview.plan.active_logical_roles(preview.connected)
        self.points.selectRow(CAMERA_ROLES.index(active[0]) if active else 0)

    def _preview_channel(self):
        if self.tabs.currentIndex() == 0 and self.points.currentRow() >= 0:
            self.preview.select(self.role())
        else:
            self.preview.pause()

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
            axes = self.settings()
            self.submit("连接两轴", partial(self.motion.connect, axes, simulated))
        except Exception as exc:
            self.tabs.setCurrentIndex(1)
            self.log_message(str(exc))

    def request_alarm(self, index):
        label = "双轴" if index is None else f"轴{index+1}"
        self.submit(f"{label} 核对报警", partial(self.motion.review_alarm, index), self.show_alarm)

    def show_alarm(self, review):
        if self.closing_result is not None or self.motion.cancel.is_set():
            self.motion.cancel_alarm_review()
            return
        self.alarm_review = review
        self.alarm_banner.hide()
        self.log_message(f"轴报警 · {review.description} · 等待人工确认")
        self.alarm_text.setText(f"{review.description}\n请先排除报警原因并检查机械和抱闸。只复位列出的轴，不使能、不松闸、不续跑。")
        self.alarm_confirm.setChecked(False)
        self.reset_accept.setEnabled(False)
        self.reset_accept.setText(f"确认清除{review.axes}报警")
        self.alarm_box.show()
        self.reset_cancel.setFocus()
        self.update_controls()

    def cancel_alarm(self):
        if self.alarm_review is not None:
            self.log_message(f"轴报警 · {self.alarm_review.axes} 已取消报警复位")
            self.motion.cancel_alarm_review()
            self.alarm_review = None
            self.alarm_box.hide()
            self.update_controls()

    def confirm_alarm(self):
        review = self.alarm_review
        if review is None or not self.alarm_confirm.isChecked():
            return
        if self.motion.cancel.is_set() or self.closing_result is not None:
            self.cancel_alarm()
            return
        self.alarm_review = None
        self.alarm_box.hide()
        self.log_message(f"轴报警 · {review.description} · 已人工确认")
        self.submit(f"轴报警 · {review.axes} 清除报警", partial(self.motion.reset_alarms, review), self.show_drive_status)

    def submit(self, label, callback, on_success=None):
        if self.alarm_review is not None or self.closing_result is not None:
            return
        if self.future is not None:
            if self.job == "读取状态" and self.pending is None:
                self.pending = (label, callback, on_success)
            return
        if self.motion.drives and self.motion.cancel.is_set():
            self.stop_motion()
            return
        self.job, self.on_success = label, on_success
        self.future = self.executor.submit(callback)
        for status in self.status_labels:
            status.setText(f"正在执行 · {label}\n等待驱动器状态反馈")
        self.update_controls()

    def update_controls(self):
        busy = self.future is not None or self.closing_result is not None or self.alarm_review is not None
        for button in self.command_buttons:
            button.setEnabled(not busy)
        connected = bool(self.motion.drives)
        if not connected:
            self.reported_alarms = [None, None]
            self.alarm_banner.clear()
        self.alarm_banner.setVisible(bool(self.alarm_banner.text()) and self.alarm_review is None)
        self.mode.setEnabled(not connected and not busy)
        self.settings_widget.setEnabled(not connected and not busy)
        self.connect_button.setEnabled(not connected and not busy)
        self.disconnect_button.setEnabled(connected and not busy)
        self.reset_all.setEnabled(connected and not busy)
        for button in self.reset_buttons:
            button.setEnabled(connected and not busy)
        self.auto_mode.setEnabled(not busy)
        self.teach_park_button.setEnabled(connected and not busy)
        self.move_park_button.setEnabled(connected and not busy and self.park_target is not None)
        self.park_enabled.setEnabled(not busy and self.park_target is not None)

    def stop_motion(self):
        self.cancel_alarm()
        self.pending = None
        self.motion.cancel.set()
        if self.future is None:
            # Stop may be requested even after a fault or loss of readiness.
            self.job, self.on_success = "停止双轴", None
            self.future = self.executor.submit(self.motion.stop)
        self.log_message("已请求停止双轴")
        self.update_controls()

    def show_drive_status(self, samples, *, refresh=None):
        self.samples = samples
        if self.alarm_review is not None and not self.alarm_review.matches(samples):
            self.cancel_alarm()
        messages = []
        for i, sample in enumerate(samples):
            reason = sample.alarm_reason
            label = self.status_labels[i]
            brake = "释放已下发" if self.motion.released[i] else "需确认抱闸"
            line = f"绝对位置  {sample.ip}    编码器  {sample.ep}\n{sample.state_text}\n{brake}"
            label.setText(line + (f"\n{reason}" if reason else ""))
            label.setStyleSheet("color:#ffb2a8" if reason else "")
            label.setToolTip(axis_problem(i, sample) if reason else sample.codes)
            key = (sample.al, sample.alarm_aux, sample.sc & 0x204) if reason else None
            previous = self.reported_alarms[i]
            if reason:
                hint = alarm_hint(sample.al, sample.alarm_aux)
                missing = "未取得辅码，" if sample.al & ALARM_WITH_DETAIL and not sample.alarm_aux else ""
                messages.append(f"轴{i+1}  {reason}。{missing}{hint}。")
                if previous != key or refresh == i:
                    self.log_message(f"轴报警 · {axis_problem(i, sample)}")
            elif previous is not None or refresh == i:
                self.log_message(f"轴报警 · 轴{i+1} 当前无报警，{sample.state_text}（{sample.codes}）")
            self.reported_alarms[i] = key
        self.alarm_banner.setText("\n".join(messages))

    def tick(self):
        if self.closing_result is not None and self.future is None:
            self._finish_close()
            return
        if self.future is not None and self.future.done():
            future, label, callback = self.future, self.job, self.on_success
            self.future = None
            try:
                result = future.result()
                if label == "读取状态":
                    self.show_drive_status(result)
                else:
                    if isinstance(result, list) and len(result) == 2 and hasattr(result[0], "ip"):
                        self.samples = result
                    self.log_message(f"{label}完成")
                if callback:
                    callback(result)
                if label == "关闭前停止与抱闸":
                    self._finish_close()
                    return
            except NoAlarmToClear as exc:
                self.log_message(str(exc))
            except Exception as exc:
                self.samples = None
                self.log_message(f"{label}失败 · {exc}")
                if label == "关闭前停止与抱闸":
                    self.closing_result = None
                    self.selected_channel = ""
                    self.motion.cancel.clear()
                    self.preview.setEnabled(True)
                if label == "读取状态":
                    self.cancel_alarm()
                    self.motion.fault = str(exc)
                    self.alarm_banner.clear()
                    for status in self.status_labels:
                        status.setToolTip("")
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
                self.cancel_alarm()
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
            self.future = self.executor.submit(self.motion.display_snapshots)
            # Read polling is short, but mutations always wait for the same worker.

    def role(self):
        row = self.points.currentRow()
        if row < 0:
            raise ValueError("请选择一个通道点位")
        return CAMERA_ROLES[row]

    def reload_points(self):
        self.reload_park()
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

    def reload_park(self):
        try:
            self.park_target, enabled = self.store.park_point(self.mode.currentIndex() == 0)
            value = "未示教" if self.park_target is None else f"轴1 {self.park_target[0]}    轴2 {self.park_target[1]}"
        except Exception as exc:
            self.park_target, enabled, value = None, False, "配置异常"
            self.log_message(str(exc))
        self.park_label.setText(f"上下料避让点\n{value}")
        self.park_enabled.setChecked(enabled)
        self.update_controls()

    def teach_park(self):
        def save(positions):
            self.store.save_park_point(positions, self.motion.simulated)
            self.reload_park()
            self.log_message("避让点已保存。确认行程后勾选「检测后返回」生效。")
        self.submit("示教上下料避让点", self.motion.teach, save)

    def toggle_park(self, checked):
        try:
            self.store.enable_park(checked, self.mode.currentIndex() == 0)
            self.log_message("已启用检测后返回避让点" if checked else "已关闭检测后返回避让点")
        except Exception as exc:
            self.log_message(f"避让点设置失败 · {exc}")
        self.reload_park()

    def move_park(self):
        if self.park_target is not None:
            self.last_arrival = None
            self.submit("移动到上下料避让点",
                        partial(self.motion.start_move, dict(enumerate(self.park_target))))

    def _axes_for_mode(self):
        return self.motion.axes if self.motion.drives else self.store.axes(self.mode.currentIndex() == 0)

    def change_mode(self):
        try:
            axes = self._axes_for_mode()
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
        def remember_arrival(samples):
            self.last_arrival = (role, self.motion.simulated, tuple(sample.ip for sample in samples))

        self.submit(f"移动到 {role}", partial(self.motion.start_move, dict(enumerate(point))), remember_arrival)

    def edit_channel(self):
        role = self.role()
        if role not in self.owner.tool_page.configured_camera_roles():
            self.log_message(f"请先在当前产品相机采集方案中启用 {role}")
            return
        self.selected_channel = role
        self.accept()

    def done(self, result):
        if self.closed or self.closing_result is not None:
            return
        self.closing_result = result
        self.cancel_alarm()
        self.preview.setEnabled(False)
        self.preview.pause()
        if self.future is not None or self.motion.drives:
            self.pending = None
            self.motion.cancel.set()
            self.log_message("正在停止双轴、抱闸并断开，完成后自动关闭页面")
            if self.future is None:
                self._begin_close()
            self.update_controls()
            return
        self._finish_close()

    def _finish_close(self):
        if self.preview.future is not None:
            self.update_controls()
            return
        if self.preview.release_error:
            self.closing_result = None
            self.selected_channel = ""
            self.preview.setEnabled(True)
            self.update_controls()
            self.log_message("自动触发仍暂停，请确认光源和相机状态后重试关闭")
            return
        if self.preview.saves:
            self.preview.status.setText(f"正在保存剩余 {len(self.preview.saves)} 张图片，完成后自动关闭")
            self.update_controls()
            return
        self.preview.shutdown()
        self.timer.stop()
        self.executor.shutdown(wait=False)
        self.closed = True
        super().done(self.closing_result)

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
    panel = getattr(runtime, "_axis_panel", None)
    reason = begin_manual_motion(runtime)
    if reason:
        QtWidgets.QMessageBox.information(owner, "双轴手动调试", reason)
        return
    try:
        if panel:
            panel.release_probe()
        page = getattr(owner, "tool_page", None)
        if getattr(page, "_debug_preview", None) is not None:
            page._stop_debug_camera_preview(clear_view=False)
            page._debug_preview.collect_saves(wait=True)
        dialog = ManualMotionDialog(owner)
        if runtime.io_profile != "legacy":
            from application.runtime.motion import check_safety_inputs

            def guard_manual(*, manual_reset=False):
                if not dialog.motion.simulated:
                    if runtime.io_profile != "axis":
                        raise RuntimeError("请核对本机设备类型")
                    return check_safety_inputs(runtime, manual_reset=manual_reset)

            dialog.motion.guard = guard_manual
        dialog.exec()
        if dialog.selected_channel:
            owner._switch_workspace("debug")
            owner.tool_page._set_current_camera_role(dialog.selected_channel)
        elif dialog.preview.latest_training_paths:
            owner.tool_page._refresh_lists()
        if dialog.preview.latest_training_paths:
            page = owner.tool_page
            path = dialog.preview.latest_training_paths.get(page.current_camera_role())
            if path:
                page.sample_list_controller.show_capture(path, training=True)
    finally:
        motion_for_runtime(runtime).guard = None
        end_manual_motion(runtime)
        owner.motion_bar.reload()
    if dialog.samples and not dialog.motion.fault:
        simulated = dialog.motion.simulated
        positions = tuple(sample.ip for sample in dialog.samples)
        role = ""
        if dialog.last_arrival:
            reached, was_simulated, point = dialog.last_arrival
            if was_simulated == simulated and positions == point and owner.motion_bar.points.get(reached) == point:
                role = reached
        owner.motion_bar.update_progress(MotionProgress(
            str(Path(dialog.product_dir)), "simulation" if simulated else "servo",
            "positioned" if role else "offline", role, positions,
        ))

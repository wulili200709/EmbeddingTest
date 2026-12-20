from datetime import datetime
from functools import partial
from pathlib import Path
from time import monotonic

from PySide6 import QtCore, QtGui, QtWidgets

from application.runtime.manual_preview import ManualPreview
from infrastructure.camera_settings_store import CameraSettingsStore
from ui.debug.tool_page.debug_camera_runtime import MAX_PENDING_SAVES, preview_service
from ui.runtime.runtime_mode_pyside6 import RuntimeImageView


class MotionPreviewPane(QtWidgets.QGroupBox):
    """Keep camera waits off both the GUI thread and the axis command worker."""

    def __init__(self, owner, log, product_dir):
        super().__init__("相机预览")
        self.owner = owner
        self.session = ManualPreview(owner.runtime_ctrl)
        self.capture_dir = Path(product_dir) / "debug_capture"
        self.log = log
        self.service = preview_service(getattr(owner, "tool_page", owner))
        self.pool = self.service.camera
        self.saves = {}
        self.displayed_save = None
        self.latest_training_paths = {}
        self.channel = None
        self.future = None
        self.job = None
        self.pending = None
        self.connecting = None
        self.release_error = ""
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self.tick)

        layout = QtWidgets.QVBoxLayout(self)
        self.route = QtWidgets.QLabel()
        self.route.setWordWrap(True)
        layout.addWidget(self.route)
        connection = QtWidgets.QHBoxLayout()
        self.serial = QtWidgets.QLineEdit()
        self.serial.setPlaceholderText("物理相机序列号")
        self.serial.setToolTip("连接成功后使用此序列号作为当前物理相机的运行绑定")
        self.serial.setClearButtonEnabled(True)
        for key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self.serial)
            shortcut.setContext(QtCore.Qt.WidgetShortcut)
            shortcut.activated.connect(self.connect_camera)
        self.connect_button = QtWidgets.QPushButton("连接相机")
        self.connect_button.setAutoDefault(False)
        self.connect_button.clicked.connect(self.connect_camera)
        connection.addWidget(QtWidgets.QLabel("序列号"))
        connection.addWidget(self.serial, 1)
        connection.addWidget(self.connect_button)
        layout.addLayout(connection)
        self.view = RuntimeImageView("")
        self.view.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.view.setWordWrap(True)
        layout.addWidget(self.view, 1)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        row = QtWidgets.QHBoxLayout()
        self.snap = QtWidgets.QPushButton("单次取图")
        self.snap.setToolTip(f"加入当前通道的训练样本，按原分辨率保存 PNG 到\n{self.capture_dir}")
        self.snap.clicked.connect(lambda: self.request("snap"))
        self.live = QtWidgets.QPushButton("实时预览")
        self.live.setCheckable(True)
        self.live.clicked.connect(self.toggle_live)
        self.light = QtWidgets.QPushButton()
        self.light.clicked.connect(self.toggle_light)
        for button in (self.snap, self.live, self.light):
            button.setAutoDefault(False)
            row.addWidget(button)
        layout.addLayout(row)
        tip = QtWidgets.QLabel("离线模拟仅模拟轴运动，取图和开灯使用实际设备。\n"
                               "切换通道或离开此页会关闭本页开启的光源。")
        tip.setWordWrap(True)
        layout.addWidget(tip)

    def select(self, role):
        self.pause()
        self.channel = self.session.plan.channel_for_role(role)
        self.show_channel(role)
        self.update_controls()

    def show_channel(self, role):
        channel = self.channel
        if channel is None:
            self.route.setText(f"{role} · 未启用")
            self.serial.clear()
            hint = "请在当前产品相机采集方案中启用该通道"
        else:
            physical = channel.physical_role
            page = getattr(self.owner, "runtime_page", None)
            serial = self.session.connected.get(physical) or (page.camera_serial(physical) if page else "")
            self.serial.setText(serial)
            port = self.session.light_port(channel)
            light = f"光源 DO{port}" if port is not None else "I/O 未连接或光源未配置"
            state = "已连接" if physical in self.session.connected else "未连接"
            self.route.setText(f"{role}  ·  物理相机 {physical}  ·  {state}  ·  {light}")
            hint = ("相机已连接，点击单次取图或实时预览" if physical in self.session.connected
                    else "相机未连接，请确认上方序列号后点击「连接相机」")
        self.view.set_runtime_pixmap(None, placeholder=hint)
        self.status.setText("单次取图保存并加入训练样本，实时预览不保存 · 滚轮缩放，双击复位")

    def connect_camera(self):
        if not self.connect_button.isEnabled() or self.channel is None:
            return
        if not self.owner._require_permission("runtime.connect_camera", "连接相机"):
            return
        self.displayed_save = None
        role = self.channel.physical_role
        serial = self.serial.text().strip()
        if not serial:
            self.status.setText(f"请输入物理相机 {role} 的序列号")
            self.serial.setFocus()
            return
        for other, bound in self.owner._runtime_physical_camera_bindings().items():
            if other != role and bound == serial:
                self.status.setText(f"序列号 {serial} 已绑定到物理相机 {other}，请核对序列号")
                return
        tool_page = self.owner.tool_page
        try:
            if tool_page.connected_debug_camera_serial() == serial:
                tool_page.release_debug_camera_for_runtime()
        except Exception as exc:
            self.log(f"释放调试相机失败 · {exc}")
            self.status.setText("无法释放调试相机，请查看日志")
            return
        self.connecting = (role, serial)
        self.job = "connect"
        self.status.setText(f"正在连接物理相机 {role} · {serial}")
        self.future = self.service.connect(
            self.session.camera, self.owner.runtime_ctrl._camera_settings_store,
            role, serial, restore=self.session.restore,
        )
        self.timer.start()
        self.update_controls()

    def finish_connect(self, future):
        role, serial = self.connecting
        self.connecting = None
        error = ""
        try:
            self.session.attach_camera(role, *future.result())
            if CameraSettingsStore().device_bindings() is None:
                self.owner.runtime_page.set_camera_serial(role, serial)
        except Exception as exc:
            error = str(exc) or "未知错误"
        self.session.refresh_cameras()
        if self.session.restore is None and self.session.lit is None:
            self.release_error = ""
        message = f"{role} · {serial} 连接失败 · {error}" if error else f"{role} · {serial} 已连接"
        self.log(message)
        self.owner._audit_event(module="运行", action="连接相机", after_value=f"{role}={serial}",
                                result="失败" if error else "成功", remark=error)
        self.owner.runtime_ctrl._update_status(message)
        if self.channel and self.channel.physical_role == role:
            self.show_channel(self.channel.role)
            if error:
                self.serial.setText(serial)
                self.status.setText("连接失败，请核对序列号和相机占用情况后重试，详情见日志")

    def update_controls(self):
        ready = not self.release_error and self.pending != "release" and self.job != "release"
        connected = self.channel is not None and self.channel.physical_role in self.session.connected
        live = self.live.isChecked()
        idle = not live and not self.future and not self.pending
        self.serial.setReadOnly(connected)
        self.serial.setEnabled(self.channel is not None and idle and ready)
        # A dropped camera may also have rejected the last exposure restore.
        recover = (connected and self.session.lit is None and self.session.restore is not None
                   and self.session.restore[0] == self.channel.physical_role)
        self.connect_button.setEnabled(self.channel is not None and idle and (ready or recover))
        self.connect_button.setText("连接中…" if self.connecting else "重新连接" if connected else "连接相机")
        full = len(self.saves) >= MAX_PENDING_SAVES
        self.snap.setEnabled(ready and connected and idle and not full)
        self.snap.setText("等待保存…" if full else "单次取图")
        self.live.setEnabled(ready and connected and (live or idle))
        self.live.setText("停止预览" if live else "实时预览")
        light_available = self.session.light_port(self.channel) is not None
        retry = bool(self.release_error) and self.future is None
        self.light.setEnabled(retry or (
            ready and (light_available or self.session.lit is not None)
            and self.pending in (None, "grab") and self.job in (None, "grab")))
        self.light.setText("重试清理" if self.release_error else
                           "关闭光源" if self.session.lit is not None else "开启光源")

    def toggle_live(self, on):
        if on:
            self.request("grab")
        else:
            if self.pending == "grab":
                self.pending = None
            self.status.setText("预览已停止 · 画面已冻结")
            self.update_controls()

    def toggle_light(self):
        if self.release_error:
            self.pause()
        else:
            self.request("on" if self.session.lit is None else "off")

    def pause(self):
        self.displayed_save = None
        self.live.setChecked(False)
        self.pending = None
        if self.future is not None or self.session.lit is not None or self.session.restore is not None:
            self.request("release")
        self.update_controls()

    def request(self, job):
        if job in ("snap", "grab"):
            self.displayed_save = None
        self.pending = job
        if not self.timer.isActive():
            self.timer.start()
        self.tick()

    def finish_saves(self):
        for save in list(self.saves):
            if not save.done():
                continue
            path, info = self.saves.pop(save)
            role, state, message = self.service.finish_save(self.owner.tool_page, save, path)
            self.log(message)
            if role:
                self.latest_training_paths[role] = str(path)
            # A later frame or a channel switch may have replaced this preview.
            if save is self.displayed_save:
                self.displayed_save = None
                self.status.setText(f"{state}  ·  {info}")

    def tick(self):
        if self.future is not None:
            if not self.future.done():
                self.finish_saves()
                self.update_controls()
                return
            future, job = self.future, self.job
            self.future = self.job = None
            try:
                if job == "connect":
                    self.finish_connect(future)
                elif job == "release":
                    future.result()
                    if self.release_error:
                        self.status.setText("已关闭预览光源并恢复相机参数")
                    self.release_error = ""
                elif job in ("snap", "grab"):
                    image, path, save = future.result()
                    info = f"{datetime.now():%H:%M:%S}  ·  {image.width()} × {image.height()}"
                    state = "实时预览" if self.live.isChecked() else "静态画面"
                    if save is not None:
                        self.saves[save] = (path, info)
                        state = "单次取图成功，正在保存…"
                    if self.pending != "release":
                        self.displayed_save = save
                        self.view.set_runtime_pixmap(QtGui.QPixmap.fromImage(image))
                        self.status.setText(f"{state}  ·  {info}")
                else:
                    future.result()
                    if self.pending != "release":
                        self.log("预览光源已开启" if job == "on" else "预览光源已关闭")
            except Exception as exc:
                self.displayed_save = None
                self.live.setChecked(False)
                if job == "release":
                    self.release_error = str(exc) or "未知错误"
                    self.pending = None
                    self.status.setText("关灯失败，请重试清理" if self.session.lit is not None else
                                        "恢复相机参数失败，请重试清理或重新连接该相机")
                else:
                    if self.pending != "release":
                        self.status.setText("取图或光源操作失败，请查看日志")
                        self.view.set_runtime_pixmap(None, placeholder="预览已停止")
                    self.pending = "release"
                self.log(f"相机预览操作失败 · {exc}")

        self.finish_saves()
        job = self.pending or ("grab" if self.live.isChecked() else None)
        if job in ("snap", "grab") and monotonic() < self.session.stable_at:
            self.status.setText("等待光源稳定")
        elif job:
            self.job, self.pending = job, None
            if job in ("snap", "grab"):
                capture_dir = self.capture_dir if job == "snap" else None
                self.future = self.service.frame(partial(self.session.grab, self.channel),
                                                 role=self.channel.role, directory=capture_dir)
            elif job == "on":
                self.future = self.pool.submit(self.session.turn_on, self.channel)
            elif job == "off":
                self.future = self.pool.submit(self.session.turn_off)
            else:
                self.future = self.pool.submit(self.session.release)
        elif not self.saves:
            self.timer.stop()
        self.update_controls()

    def shutdown(self):
        self.timer.stop()

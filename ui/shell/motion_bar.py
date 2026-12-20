"""Shared motion readout for the debug and runtime workspaces."""

from PySide6 import QtCore, QtWidgets

from application.runtime.motion import settings_for_runtime
from services.automatic_motion import PARK_ROLE, MotionProgress
from ui.axis_alarm_dialog import open_axis_alarms
from ui.axis_recovery_dialog import open_axis_recovery
from ui.i18n import LANG_EN, language_code


def text(zh, en):
    return en if language_code() == LANG_EN else zh


STAGES = {
    "idle": ("未连接", "Disconnected"),
    "waiting": ("运行中 · 等待触发", "Running · Waiting for trigger"),
    "waiting_ng_box": ("NG · 等待入盒", "NG · Waiting for NG box"),
    "connecting": ("连接双轴中", "Connecting"),
    "preparing": ("准备定位", "Preparing"),
    "enabling_1": ("等待轴1使能确认", "Waiting for axis 1 enable"),
    "enabling_2": ("等待轴2使能确认", "Waiting for axis 2 enable"),
    "enabled": ("双轴使能已确认", "Both axes enabled"),
    "axes_ready": ("双轴准备完成", "Both axes ready"),
    "moving": ("定位中", "Moving"),
    "arrived": ("双轴已到位", "In position"),
    "capturing": ("已到位 · 采集中", "In position · Capturing"),
    "inspecting": ("已到位 · 检测中", "In position · Inspecting"),
    "parking": ("回位中 · 禁止取料", "Parking · Do not unload"),
    "parked": ("已到位 · 等待复核", "At park · Verifying"),
    "stopping": ("停止中", "Stopping"),
    "positioned": ("上次到位 · 已断开", "Last reached · Disconnected"),
    "complete": ("本轮完成 · 已断开", "Complete · Disconnected"),
    "recovered": ("已回避让点 · 已断开", "At park · Disconnected"),
    "offline": ("已断开 · 位置待确认", "Disconnected · Unverified"),
    "error": ("异常 · 位置待确认", "Error · Unverified"),
}
IN_POSITION = {"arrived", "capturing", "inspecting", "parked"}
INACTIVE = {"idle", "offline", "positioned", "complete", "error", "recovered"}


def error_label(detail):
    # Keep the full drive data in the tooltip. The bar only has room for a short cause.
    title = detail.partition("，")[0].partition("：")[0].strip()
    if language_code() == LANG_EN:
        if title == "光栅未就绪":
            return "Light curtain not clear"
        if title == "安全反馈未就绪":
            return "Safety feedback not ready"
        for axis in (1, 2):
            if title == f"轴{axis}使能确认超时":
                return f"Axis {axis} enable timeout"
            if title.startswith(f"轴{axis}") and "STO" in title:
                return f"Axis {axis} STO alarm"
        return STAGES["error"][1]
    if not title:
        return STAGES["error"][0]
    return title if len(title) <= 22 else title[:21] + "…"


class MotionBar(QtWidgets.QFrame):
    stopAvailableChanged = QtCore.Signal(bool)
    operationChanged = QtCore.Signal(str, str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.state = MotionProgress("", "disabled", "idle")
        self.points = {}
        self.roles = []
        self.setObjectName("motionBar")
        self.setStyleSheet("""
            #motionBar { background:#272d32; border-bottom:1px solid #46515a; }
            #motionBar QLabel { color:#e4e9ee; background:transparent; }
        """)
        line = QtWidgets.QHBoxLayout(self)
        line.setContentsMargins(10, 6, 10, 6)
        line.setSpacing(14)
        self.mode = QtWidgets.QLabel()
        self.channel = QtWidgets.QLabel()
        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.PlainText)
        self.input_warning = QtWidgets.QLabel()
        self.input_warning.setStyleSheet("color:#ff9292; font-weight:600")
        self.input_warning.hide()
        self.values = QtWidgets.QLabel()
        self.values.setMinimumWidth(40)
        self.status.setMinimumWidth(92)
        self.mode.setStyleSheet("font-weight:600; color:#a7d7ff")
        self.channel.setStyleSheet("font-weight:600;")
        for label in (self.mode, self.channel, self.status, self.input_warning, self.values):
            line.addWidget(label)
        line.addStretch()
        self.alarm_button = QtWidgets.QPushButton(text("清除报警", "Clear alarms"))
        self.alarm_button.setToolTip(text("停机后核对并清除两轴当前报警", "Review and clear alarms when stopped"))
        self.alarm_button.clicked.connect(lambda: open_axis_alarms(self.window))
        line.addWidget(self.alarm_button)
        self.recovery_button = QtWidgets.QPushButton(text("双轴安全复位", "Axis recovery"))
        self.recovery_button.setToolTip(text("核对并清除轴报警，单独确认后返回当前产品的避让点",
                                             "Review drive alarms, then separately confirm a return to park"))
        self.recovery_button.setStyleSheet(
            "QPushButton:enabled{background:#245e88;color:white;padding:4px 12px;border-radius:4px}"
            "QPushButton:hover:enabled{background:#3276a7}")
        self.recovery_button.clicked.connect(lambda: open_axis_recovery(self.window))
        line.addWidget(self.recovery_button)
        self.hide()

    def bind(self):
        window = self.window
        window.runtime_ctrl.motionProgress.connect(self.update_progress)
        window.runtime_ctrl.axisInputsChanged.connect(self.render)
        window.tool_page.sessionLoaded.connect(self.reload)
        window.tool_page.currentRoleChanged.connect(self.render)
        window.main_pages.currentChanged.connect(self.render)
        self.reload()

    def reload(self):
        store = settings_for_runtime(self.window.runtime_ctrl)
        product = str(store.points_path.parent)
        self.roles = self.window.tool_page.configured_camera_roles()
        try:
            mode = store.automatic_mode()
            raw = {} if mode == "disabled" else store.points(mode == "simulation")
            points = {role: tuple(pair) for role, pair in raw.items()
                      if isinstance(pair, list) and len(pair) == 2 and all(type(n) is int for n in pair)}
        except (ValueError, OSError, AttributeError) as exc:
            mode, points = "invalid", {}
            self.state = MotionProgress(product, mode, "error", detail=str(exc))
        if (self.state.product, self.state.mode, self.points) != (product, mode, points) and mode != "invalid":
            self.state = MotionProgress(product, mode, "idle")
        self.points = points
        self.setVisible(mode != "disabled")
        self.render()

    @QtCore.Slot(object)
    def update_progress(self, event):
        if (event.product, event.mode) != (self.state.product, self.state.mode):
            return
        if event == self.state:
            return
        previous = self.state.stage
        self.state = event
        # Clear the last result during motion. Arrival alone never publishes OK.
        if previous != event.stage:
            notice = {
                "connecting": "AXIS_ACTIVE", "moving": "AXIS_ACTIVE",
                "parking": "PARKING", "error": "INTERRUPTED",
                "recovered": "REINSPECT",
            }.get(event.stage)
            if event.stage == "enabling_1" and event.role == PARK_ROLE:
                notice = "PARKING"
            if notice:
                self.operationChanged.emit(notice, event.detail)
        self.render()

    def render(self):
        state = self.state
        active = state.stage not in INACTIVE
        self.stopAvailableChanged.emit(active and state.stage != "stopping")
        if state.mode == "disabled":
            return
        debug = self.window.main_pages.currentWidget() == self.window.tool_page
        self.alarm_button.setVisible(state.mode == "servo" and not debug)
        self.alarm_button.setEnabled(not active)
        self.recovery_button.setVisible(state.mode == "servo" and not debug)
        self.recovery_button.setEnabled(not active)
        role = state.role or (state.order[0] if state.order else "")
        if (debug and not active) or not role:
            role = self.window.tool_page.current_camera_role() if debug else next(iter(self.roles), "")
        if state.stage == "recovered" and not debug:
            role = PARK_ROLE
        target = state.targets if (active and state.role) or role == PARK_ROLE else self.points.get(role)
        mode_names = {"simulation": ("模拟轴", "Simulated"), "servo": ("实体双轴", "Servo"),
                      "invalid": ("轴配置异常", "Invalid setup")}
        panel = getattr(self.window.runtime_ctrl, "_axis_panel", None)
        warning = ""
        if state.mode == "servo" and not debug and panel is not None:
            levels = panel.state.previous or {}
            if levels.get("curtain_clear") is False:
                warning = text("光栅未就绪", "Light curtain not clear")
            elif levels.get("safety_ok") is False:
                warning = text("安全反馈未就绪", "Safety feedback not ready")
        self.input_warning.setText(warning)
        self.input_warning.setVisible(bool(warning))
        if state.mode == "servo" and not debug and getattr(panel, "single_cycle", False):
            self.mode.setText(text("双轴单件 · 绿钮或脚踏", "Single cycle · Green or pedal"))
        else:
            self.mode.setText(text(*mode_names[state.mode]))
        step = ""
        if role in state.order and (active or not debug):
            step = f"  {state.order.index(role) + 1}/{len(state.order)}"
        self.channel.setText(text("上下料避让点", "Park position") if role == PARK_ROLE else role + step)
        if not debug and not state.role and state.stage in {
            "connecting", "preparing", "enabling_1", "enabling_2", "enabled", "axes_ready", "error"
        }:
            # A failed startup has no commanded camera target.
            self.channel.setText(text("双轴", "Axes"))
            target = None
        label = text(*STAGES[state.stage])
        color = "#c1cbd2"
        if state.stage == "error":
            label = text("上次中止 · ", "Last abort · ") + error_label(state.detail)
            color = "#ff9292"
        elif state.stage in IN_POSITION or state.stage == "axes_ready" or (state.stage == "recovered" and not debug):
            color = "#73dfa9"
        elif active:
            color = "#ffd07a"
        elif target is None:
            label = text("未示教", "Not taught")
        elif debug and state.role and state.role != role:
            label = text("已断开 · 位置待确认", "Disconnected · Unverified")
        self.status.setText(label)
        self.status.setStyleSheet(f"color:{color};font-weight:600")
        self.status.setToolTip(state.detail)
        pos = state.positions or ("—", "—")
        dest = target or ("—", "—")
        source = text("反馈", "Actual") if active else text("上次反馈", "Last")
        self.values.setText(f"{source} / {text('目标', 'Target')}    "
                            f"{text('轴', 'Axis ')}1  {pos[0]} / {dest[0]}      "
                            f"{text('轴', 'Axis ')}2  {pos[1]} / {dest[1]}")
        self.values.setToolTip(self.values.text())

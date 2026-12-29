"""Drive the conveyor domain controller with virtual time, camera results and I/O."""
from __future__ import annotations

from dataclasses import dataclass

from devices.io_mapping import business_to_level, level_to_business
from domain.conveyor_line import ConveyorState

from .conveyor_workflow import (
    CAMERA, FAULT_SIGNALS, GOOD, JAM, REJECT, VALVE, WASTE, ConveyorWorkflow,
)


def scenarios(flow: ConveyorWorkflow):
    cases = {
        "ok": "正常 · 良品放行", "ng": "正常 · NG 气吹",
        "pair": "连续两件 · 结果逆序", "late": "停带等待后恢复",
        "empty": "进料漏记 · 剔除位触发", "reject": "剔除位无信号",
        "result": "检测结果超时", "good": "良品口无信号",
        "wrong": "NG 后良品口触发",
    }
    if flow.config.waste_outlet_confirmation_enabled:
        cases["waste"] = "废料口无信号"
    else:
        cases["overlap"] = "前件 NG · 后件 OK 窗口重叠"
    if flow.config.end_test_sensor_enabled:
        cases["jam"] = "堵料光电持续有效"
    for key, point in flow.stations.items():
        if point.action == "到位确认":
            cases["miss/" + key] = f"{point.port} · {point.label} 未触发"
    return cases


@dataclass(frozen=True)
class Diagnosis:
    code: str
    title: str
    details: str
    location: str


def diagnose(flow, state):
    """Translate actual controller fault codes, never infer a failed part from one edge."""
    code = state["fault_code"]
    if not code:
        return None
    key = state["fault_input"] or FAULT_SIGNALS.get(code)
    station = flow.stations.get(key)
    if code.startswith("CHECKPOINT_") and station:
        message = state["fault_detail"]
        checks = (station.help_text,)
        location = station.label
    elif code in flow.guides:
        message, checks = flow.guides[code]
        location = code
    else:
        message, checks = "控制器报警", (state["fault_detail"],)
        location = ""
    lines = []
    if station:
        title = f"{station.port} {station.label} · {message}"
        active = state["inputs"].get(key, False)
        level = business_to_level(active, station.channel.active_high)
        expected = ("已收到触发" if code in ("RESULT_NOT_READY", "REJECT_FAILED_WRONG_OUTLET",
                                             "FIFO_UNDERFLOW", "CHECKPOINT_UNEXPECTED")
                    else f"预期{station.edge}")
        lines.append(f"{expected}（{station.polarity}有效）  当前模拟输入 {int(level)}"
                     f"（{'有效' if active else '无效'}）")
    else:
        title = message
    config = flow.config
    limits = {
        "ITEM_ARRIVAL_TIMEOUT": f"进料至剔除位累计开带 {config.front_to_reject_max_run_ms} ms",
        "RESULT_NOT_READY": f"剔除位停带等待 {config.inspection_result_wait_timeout_ms} ms",
        "GOOD_OUTLET_TIMEOUT": f"放行后累计开带 {config.good_outlet_arrival_max_run_ms} ms",
        "WASTE_OUTLET_TIMEOUT": f"分流后累计开带 {config.waste_outlet_arrival_max_run_ms} ms",
        "JAM_DETECTED": f"持续有效 {config.end_test_blocked_timeout_s:g} 秒",
    }
    if code in limits:
        lines.append(limits[code])
    lines.extend(f"{i}. {text}" for i, text in enumerate(checks, 1))
    if state["fault_recovery"] == "PURGE_REQUIRED":
        lines.append("控制器要求清线，消音不会解除故障。")
    return Diagnosis(code, title, "\n".join(lines), location)


class ConveyorBench:
    """Inputs are already debounced, as at the real DI poller's output boundary."""
    def __init__(self, flow: ConveyorWorkflow):
        self.flow = flow
        self.ms = 0
        self.trace: list[str] = []
        self.requests: list[tuple[int, int]] = []
        self.outputs: dict[str, bool] = {}
        self.line = flow.controller(clock=lambda: self.ms / 1000,
                                    output_writer=self._output, inspection_requester=self._request)
        inputs = dict.fromkeys(flow.mapping.di_names(), False)
        inputs.update(safety_ok=True, door_closed=True, door_upper_closed=True)
        self.line.initialize_inputs(inputs)
        self.trace.clear()

    def note(self, text):
        self.trace.append(f"{self.ms:>5} ms   {text}")

    def _output(self, name, value):
        if self.outputs.get(name) == value:
            return
        self.outputs[name] = value
        if name in (VALVE, "conveyor_run"):
            port = self.flow.mapping.get_output(name).channel
            if name == VALVE:
                action = self.flow.valve_label + ("开启" if value else "关闭")
            else:
                action = "皮带运行" if value else "皮带停止"
            self.note(f"DO{port}  {action}")

    def _request(self, sequence, epoch):
        self.requests.append((sequence, epoch))
        self.note(f"第 {sequence} 件入队，提交模拟拍照检测")

    def advance(self, duration_ms):
        # Give the controller its intermediate ticks as well. A long gap
        # between sensors must not hide a blow pulse or an earlier timeout.
        deadline = self.ms + duration_ms
        while self.ms < deadline and not self.stopped:
            self.ms = min(deadline, self.ms + self.flow.config.poll_interval_ms)
            self.line.tick()

    def start(self):
        self.note("模拟启动按钮，安全和门信号就绪")
        self.line.handle_input_change("start_button", True)
        self.line.handle_input_change("start_button", False)

    def input_level(self, key, level):
        station = self.flow.stations[key]
        active = level_to_business(level, station.channel.active_high)
        old = self.line.inputs[key]
        if old != active and active == (station.edge != "变为无效"):
            self.note(f"{station.port}  {station.label}  {int(not level)}→{int(level)}  {station.action}")
        self.line.handle_input_change(key, active)

    def pulse(self, key):
        channel = self.flow.stations[key].channel
        self.input_level(key, channel.active_high)
        self.input_level(key, not channel.active_high)

    def feed(self):
        previous = len(self.requests)
        self.pulse(CAMERA)
        if len(self.requests) != previous:
            self.line.capture_completed(*self.requests[-1])

    def result(self, index, value):
        request = self.requests[index]
        self.note(f"第 {request[0]} 件检测返回 {value}")
        self.line.inspection_completed(*request, value)

    @property
    def stopped(self):
        return self.line.state == ConveyorState.FAULT_STOPPED

    def _points(self, target, case):
        for point in self.flow.points_before(target):
            if case == "miss/" + point.channel.name:
                self.note(f"模拟 {point.port} 未触发，等待 {point.timeout_ms} ms")
                self.advance(point.timeout_ms + 1)
                return
            self.advance(min(120, point.timeout_ms // 2))
            if self.stopped:
                return
            self.pulse(point.channel.name)
            if self.stopped:
                return

    def _outlet(self, good, case):
        cfg = self.flow.config
        started = self.ms
        if good:
            self._points(GOOD, case)
            if self.stopped:
                return
        else:
            if cfg.reject_blow_delay_ms:
                self.advance(cfg.reject_blow_delay_ms)
            self.advance(cfg.reject_blow_duration_ms + 1)
        limit = cfg.good_outlet_arrival_max_run_ms if good else cfg.waste_outlet_arrival_max_run_ms
        minimum = cfg.good_outlet_arrival_min_run_ms if good else cfg.waste_outlet_arrival_min_run_ms
        guard = not good and not cfg.waste_outlet_confirmation_enabled and case != "wrong"
        if guard or case in ("good", "waste"):
            self.note("等待良品口防错窗口结束" if guard else "模拟出口信号缺失")
            self.advance(max(0, started + limit + 1 - self.ms))
            if guard and not self.stopped:
                self.note("防错窗口内未收到良品口信号，未要求废料口逐件确认")
        else:
            self.advance(max(0, started + (minimum + limit) // 2 - self.ms))
            if not self.stopped:
                self.pulse(GOOD if good or case == "wrong" else WASTE)

    def _drive(self, case):
        self.start()
        if case == "empty":
            self.pulse(REJECT)
            return
        cfg = self.flow.config
        if case == "jam":
            self.input_level(JAM, self.flow.stations[JAM].channel.active_high)
            self.advance(round(cfg.end_test_blocked_timeout_s * 1000) + 1)
            return
        self.feed()
        self._points(REJECT, case)
        if self.stopped:
            return
        good = case not in ("ng", "wrong", "waste")
        if case in ("pair", "overlap"):
            self.advance(600)
            if self.stopped:
                return
            self.feed()
            if self.stopped:
                return
            self._points(REJECT, case)
            if self.stopped:
                return
            self.advance(80)
            self.result(1, "OK" if case == "overlap" else "NG")
        if case == "overlap":
            # No DI8 per-piece confirmation. The first NG remains in the
            # outlet queue while the next good workpiece is approaching.
            self.result(0, "NG")
            self.advance(200)
            self.pulse(REJECT)
            self.advance(cfg.reject_blow_delay_ms + cfg.reject_blow_duration_ms + 1)
            self.note("第 1 件 NG，良品口防错窗口尚未结束")
            self.advance(400)
            self.pulse(REJECT)
            self.note("第 2 件 OK，等待良品口确认")
            self._outlet(True, case)
            return
        if case not in ("result", "late"):
            self.advance(100)
            self.result(0, "OK" if good else "NG")
        if case == "reject":
            self.note("模拟剔除位未触发")
            self.advance(max(0, cfg.front_to_reject_max_run_ms + 1 - self.ms))
            return
        self.advance(200)
        if self.stopped:
            return
        self.pulse(REJECT)
        if self.line.state == ConveyorState.WAITING_INSPECTION:
            self.note("第 1 件已到剔除位，停带等待结果")
            if case == "result":
                self.advance(cfg.inspection_result_wait_timeout_ms + 1)
                return
            self.advance(min(400, cfg.inspection_result_wait_timeout_ms // 2))
            self.result(0, "OK")
        if self.stopped:
            return
        self.note("第 1 件放行，等待良品口确认" if good else "第 1 件 NG，安排气吹")
        self._outlet(good, case)
        if case == "pair" and not self.stopped:
            self.advance(250)
            self.pulse(REJECT)
            if not self.stopped:
                self.note("第 2 件 NG，安排气吹")
                self._outlet(False, case)

    def run(self, case):
        if case not in scenarios(self.flow):
            raise ValueError("请选择有效的皮带线测试场景")
        self._drive(case)
        state = self.line.snapshot()
        fault = diagnose(self.flow, state)
        if fault:
            self.note(f"报警  {fault.code}")
        elif state["inflight_count"] or state["capture_pending_count"] or self.outputs[VALVE]:
            raise ValueError("模拟结束仍有未完成的动作，请核对皮带线时序参数")
        else:
            self.note(f"完成 {len(self.requests)} 件，待确认 0 件")
        return self.trace, fault

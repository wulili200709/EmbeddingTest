"""Restricted, synchronous I/O operations for a single inspection cycle."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, replace


RESERVED_INPUTS = {"ng_box", "machine_on", "machine_off", "safety_ok", "curtain_clear",
                   "reset_button", "reset_ok"}
TOWER_OUTPUTS = frozenset({"tower_red", "tower_green", "tower_blue"})
RESERVED_OUTPUTS = TOWER_OUTPUTS | {"buzzer", "run_led", "reset_led", "stop_led"}
_DO = re.compile(r"DO_?([0-9]+)", re.IGNORECASE)
DEFAULT_NAMES = {"脚踏开关": "foot_switch", "脚踏触发": "foot_switch", "废品信号": "reject_signal",
                 "预留输入1": "reserved_in_1", "预留输入2": "reserved_in_2",
                 "预留输出1": "reserved_out_1", "预留输出2": "reserved_out_2",
                 **{f"相机{i}光源": f"light_cam{i}" for i in range(1, 5)}}
INPUTS = ("等待输入", "输入判断")


def signal_name(value, *, allow_do=False):
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or len(value) > 64 or not value.isprintable()):
        raise ValueError("请填写有效的信号名称")
    if re.fullmatch(r"(?i)D[IO][_ .-]*[0-9]+", value):
        match = _DO.fullmatch(value)
        if not allow_do or not match:
            raise ValueError("仅输出支持 DO0 至 DO15，输入和别名左侧请使用名称")
        if int(match[1]) > 15:
            raise ValueError(f"{value} 超出输出范围 DO0 至 DO15")
    return value


def milliseconds(value, key, maximum=10000):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{key} 应为 1 到 {maximum} 之间的整数，单位为毫秒")
    return value


@dataclass(frozen=True)
class Action:
    kind: str
    name: str = ""
    ms: int = 0
    state: bool = True
    yes: tuple[Action, ...] = ()
    no: tuple[Action, ...] = ()

    def describe(self):
        if self.kind == "延时":
            return f"延时  {self.ms} ms"
        if self.kind in INPUTS:
            text = f"{self.kind}  {self.name} {'有效' if self.state else '无效'}"
            return text + (f"  超时 {self.ms} ms" if self.ms else "")
        return f"{self.kind}  {self.name}" + (f"  {self.ms} ms" if self.ms else "")


def actions(items, depth=0):
    if not isinstance(items, list) or depth > 2:
        raise ValueError("动作应为列表，输入判断最多嵌套两层")
    result = []
    for item in items:
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(f"每步限一个 I/O 动作，请检查 {str(item)[:60]}")
        kind, value = next(iter(item.items()))
        kind = {"开启": "输出开启", "关闭": "输出关闭"}.get(kind, kind)
        if kind in ("输出开启", "输出关闭"):
            step = Action(kind, signal_name(value, allow_do=True))
        elif kind == "延时":
            step = Action(kind, ms=milliseconds(value, kind))
        elif kind == "输出脉冲":
            if not isinstance(value, dict) or set(value) != {"信号", "时长"}:
                raise ValueError("输出脉冲须包含信号和时长")
            step = Action(kind, signal_name(value["信号"], allow_do=True), milliseconds(value["时长"], kind))
        elif kind in INPUTS:
            if kind == "等待输入" and isinstance(value, str):
                value = {"信号": value}
            fields = {"超时"} if kind == "等待输入" else {"成立", "否则"}
            if (not isinstance(value, dict) or "信号" not in value
                    or set(value) - {"信号", "状态"} - fields):
                raise ValueError(f"{kind} 参数错误，请参考 I/O 示例")
            name = signal_name(value["信号"])
            state = value.get("状态", "有效")
            if state not in ("有效", "无效"):
                raise ValueError(f"{kind} 的状态应为有效或无效")
            if kind == "等待输入":
                step = Action(kind, name, milliseconds(value.get("超时", 5000), "超时", 60000),
                              state == "有效")
            else:
                if not value.get("成立"):
                    raise ValueError("输入判断需要非空的成立分支")
                step = Action(kind, name, state=state == "有效",
                              yes=actions(value["成立"], depth + 1),
                              no=actions(value.get("否则", []), depth + 1))
        else:
            raise ValueError(f"此位置不支持「{kind}」，请检查流程步骤")
        result.append(step)
    return tuple(result)


def walk(steps):
    for step in steps:
        yield step
        yield from walk(step.yes)
        yield from walk(step.no)


@dataclass(frozen=True)
class Program:
    # Ordinary gaps surround each capture. Axis gaps surround the loop and park.
    gaps: tuple = ()
    positioned: tuple = ()
    captured: tuple = ()
    saved: tuple = ()
    ok: tuple = ()
    ng: tuple = ()
    confirmed: tuple = ()
    aliases: tuple = ()
    light_delays: tuple = ()

    def groups(self):
        return (*self.gaps, self.positioned, self.captured, self.saved, self.ok, self.ng, self.confirmed)

    def inputs(self):
        return dict.fromkeys(a.name for g in self.groups() for a in walk(g) if a.kind in INPUTS)

    def validate_budget(self, repeats):
        total = sum(a.ms for g in self.groups() for a in walk(g))
        total += (repeats - 1) * sum(a.ms for a in walk(self.positioned + self.captured))
        if total > 120000:
            raise ValueError("流程中所有延时、脉冲和输入超时合计不能超过 120000 ms")


class Signals:
    """Resolve business keys, cabinet labels and local aliases before any I/O."""
    def __init__(self, mapping, aliases=(), *, test_tower=False):
        self.mapping = mapping
        self.test_tower = test_tower
        self.aliases = dict(aliases)
        self.do_aliases = set()
        for alias, target in aliases:
            if _DO.fullmatch(target):
                self.do_aliases.add(alias)
                self.aliases[alias] = self._output_key(target)
            elif target not in mapping.di_names() + mapping.do_names():
                raise ValueError(f"信号别名 {alias} 所指的 {target} 未映射，请填写映射名称或 DO 编号")

    def _output_key(self, token):
        # Always bind through the live mapping so the board's polarity and ownership apply.
        index = int(_DO.fullmatch(token)[1])
        io = self.mapping
        keys = [k for k in io.do_names() if io.get_output(k).channel == index]
        if not keys:
            raise ValueError(f"DO{index} 未映射，请在点位表核对输出及有效电平")
        if len(keys) != 1:
            raise ValueError(f"DO{index} 重复映射，无法确定输出")
        if token in io.do_names() and token != keys[0]:
            raise ValueError(f"{token} 与映射名称有歧义，请核对点位表")
        return keys[0]

    def resolve(self, name, output=False):
        io = self.mapping
        if not output and (name in self.do_aliases or _DO.fullmatch(name)):
            raise ValueError(f"{name} 指向 DO 输出，不能作为输入或触发信号")
        names = io.do_names() if output else io.di_names()
        channel = io.get_output if output else io.get_input
        prefix = "DO" if output else "DI"
        matches = {key for key in names if name == key or any(
            name in io.panel_labels.get(f"{prefix}{index}", {}).values()
            for index in channel(key).channels)}
        if output and _DO.fullmatch(name):
            matches.add(self._output_key(name))
        for lookup in (DEFAULT_NAMES, self.aliases):
            if name in lookup:
                matches.add(lookup[name])
        if len(matches) > 1:
            raise ValueError(f"{prefix} 名称 {name} 有歧义，请使用唯一的映射名称")
        if not matches or not matches.issubset(names):
            raise ValueError(f"{prefix} 信号 {name} 未映射")
        key = matches.pop()
        index = channel(key).channel
        if not 0 <= index < 16 or sum(channel(k).channel == index for k in names) != 1:
            raise ValueError(f"{prefix}{index} 点位越界或重复映射，无法使用 {name}")
        if output and key in TOWER_OUTPUTS:
            if not self.test_tower:
                raise ValueError(f"DO{index} {key} 由系统管理，试灯请使用「I/O 测试流程」")
        elif key in (RESERVED_OUTPUTS if output else RESERVED_INPUTS):
            raise ValueError(f"{prefix}{index} {key} 由系统管理，不能作为通用 I/O 信号")
        return key

    def trigger(self, workflow):
        key = self.resolve(workflow.trigger)
        if key == "foot_switch" and workflow.edge != "上升沿":
            raise ValueError("脚踏仅支持上升沿触发")
        return key

    def bind_actions(self, group):
        return tuple(replace(a, name=self.resolve(a.name, a.kind not in INPUTS) if a.name else "",
                             yes=self.bind_actions(a.yes), no=self.bind_actions(a.no)) for a in group)

    def bind(self, program, lights):
        resolve = self.bind_actions
        gaps = [resolve(g) for g in program.gaps]
        delays = []
        # Explicit camera light blocks are executed by the existing light controller.
        # Never issue a second, independent write to the same light.
        for i, (role, index) in enumerate(lights):
            before, after = gaps[i:i + 2]
            if len(before) < 2 or not after:
                continue
            on, delay = before[-2:]
            if (on.kind == "输出开启" and on.name.startswith("light_cam") and delay.kind == "延时"
                    and after[0] == Action("输出关闭", on.name)):
                if on.name != f"light_cam{index}":
                    raise ValueError(f"{role} 的光源与当前采集方案不一致")
                gaps[i], gaps[i + 1] = before[:-2], after[1:]
                delays.append((role, delay.ms))
        bound = replace(program, gaps=tuple(gaps), positioned=resolve(program.positioned),
                        captured=resolve(program.captured), saved=resolve(program.saved),
                        ok=resolve(program.ok), ng=resolve(program.ng), confirmed=resolve(program.confirmed),
                        light_delays=tuple(delays))
        for group in bound.groups():
            for a in walk(group):
                if a.name.startswith("light_cam") and a.kind not in INPUTS:
                    raise ValueError("光源须按开启、延时、拍照检测、关闭连续编写，双轴沿用通道打光")
        return bound


class Rehearsal:
    def __init__(self, inputs):
        self.steps = []
        self.inputs = inputs or {}
        self.owned = set()
        self.stopped = False

    def add(self, *lines):
        if not self.stopped:
            self.steps.extend(lines)

    def run(self, group):
        for a in group:
            if self.stopped:
                break
            text = a.describe()
            if a.kind == "输入判断":
                passed = self.inputs.get(a.name, True) == a.state
                self.add(text + (" → 成立" if passed else " → 否则"))
                self.run(a.yes if passed else a.no)
            elif a.kind == "等待输入" and self.inputs.get(a.name, a.state) != a.state:
                self.add(text, "等待超时，停止本轮并关闭流程输出")
                self.stopped = True
            else:
                self.add(text)
                if a.kind == "输出开启":
                    self.owned.add(a.name)
                if a.kind in ("输出关闭", "输出脉冲"):
                    self.owned.discard(a.name)

    def finish(self):
        for name in sorted(self.owned):
            self.steps.append(f"收尾关闭  {name}")
        return self.steps


class CycleIO:
    """A new instance per accepted job. Only this job's outputs are cleaned up."""
    def __init__(self, program, io, stop, log, permission, *, guard=None):
        self.program = program
        self.io, self.stop, self.log, self.permission = io, stop, log, permission
        self.owned = set()
        self.motion = None
        self.guard = guard

    def check(self):
        if self.stop is not None and self.stop.is_set():
            raise InterruptedError("I/O 流程已停止")
        if self.motion is not None:
            self.motion.check()
        if self.guard:
            self.guard()

    def wait(self, ms, condition=None, reason=""):
        deadline = time.monotonic() + ms / 1000
        while True:
            self.check()
            if condition is not None and condition():
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if condition is not None:
                    raise TimeoutError(f"等待 {reason} 超时（{ms} ms）")
                return
            time.sleep(min(.02, remaining))

    def run(self, group):
        self.check()
        for a in group:
            self.check()
            self.log("[流程] " + a.describe())
            if a.kind == "延时":
                self.wait(a.ms)
            elif a.kind == "等待输入":
                self.wait(a.ms, lambda: self.io.read_input(a.name) == a.state, a.name)
            elif a.kind == "输入判断":
                passed = self.io.read_input(a.name) == a.state
                self.log(f"[流程] {a.name} → " + ("成立" if passed else "否则"))
                self.run(a.yes if passed else a.no)
            elif a.kind == "输出关闭":
                self.io.set_output(a.name, False)
                self.owned.discard(a.name)
            elif a.kind in ("输出开启", "输出脉冲"):
                self.owned.add(a.name)
                self.io.set_output(a.name, True)
                if a.kind == "输出脉冲":
                    self.wait(a.ms)
                    self.io.set_output(a.name, False)
                    self.owned.discard(a.name)
            else:
                raise ValueError(f"未知流程动作 {a.kind}")

    def stable_delay(self, role, default, board_light):
        delay = dict(self.program.light_delays).get(role)
        if delay and not board_light:
            raise ValueError(f"{role} 未启用板卡光源，无法执行指定打光")
        if delay:
            self.log(f"[流程] {role} 打光等待 {delay} ms")
        if board_light:
            self.wait(delay or default)
        self.check()

    def after_record(self, workflow, ok, tower):
        p = self.program
        self.run(p.saved)
        self.check()
        workflow.show_result(tower, ok)
        self.run(p.ok if ok else p.ng)
        if not ok and p.confirmed:
            self.log("[流程] 等待 NG 入盒确认")
            self.wait(60000, lambda: self.permission.has_pending_release, "NG 入盒确认")
            self.run(p.confirmed)

    def close(self):
        errors = []
        for name in sorted(self.owned):
            try:
                self.io.set_output(name, False)
                self.owned.discard(name)
                self.log(f"[流程] 收尾关闭 {name}")
            except Exception as exc:
                errors.append(f"{name} {exc}")
        if errors:
            raise RuntimeError("流程输出关闭失败，" + "、".join(errors))

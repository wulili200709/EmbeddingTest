"""One-shot I/O diagnostics. This format has no product, axis or capture operations."""
from __future__ import annotations

from dataclasses import dataclass

from common.app_paths import packaged_embedding_test_root
from .inspection_workflow import _fields, _load, read_text, take_aliases
from .workflow_io import INPUTS, RESERVED_INPUTS, TOWER_OUTPUTS, Action, CycleIO, Program, Signals, actions, walk


def example(mapping, with_input=False):
    folder = packaged_embedding_test_root(__file__) / "config" / "defaults" / "workflows"
    source = read_text(folder / ("io_test_input.yaml" if with_input else "io_test.yaml"))
    # Never guess the purpose of a custom output. The operator can select it by name.
    if mapping is not None:
        for key in ("reserve_1", "reserved_out_1", "light_cam1"):
            if key in mapping.do_names():
                source = source.replace("测试灯: reserved_out_1", f"测试灯: {key}")
                break
        if with_input and "foot_switch" not in mapping.di_names():
            key = next((n for n in mapping.di_names() if n not in RESERVED_INPUTS), None)
            if key:
                import yaml
                data = _load(source)
                data["信号别名"]["开始信号"] = key
                source = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    return source


@dataclass(frozen=True)
class TestPlan:
    name: str
    steps: tuple[Action, ...]
    inputs: tuple
    outputs: tuple

    @property
    def tests_tower(self):
        return any(cfg.name in TOWER_OUTPUTS for cfg in self.outputs)

    def ports(self):
        for direction, signals in (("DI", self.inputs), ("DO", self.outputs)):
            for cfg in signals:
                level = "高" if cfg.active_high else "低"
                yield f"{direction}{cfg.channel}   {cfg.name}   {level}电平有效"


def compile_test(source, mapping):
    data = _load(source)
    if not isinstance(data, dict) or "测试流程" not in data:
        raise ValueError("请选择独立 I/O 测试文件，或载入试灯示例")
    aliases = take_aliases(data)
    version, name, items = _fields(data, "顶层", "格式版本", "名称", "测试流程")
    if version != 1:
        raise ValueError("仅支持格式版本 1")
    if not isinstance(name, str) or not name.strip() or len(name) > 60 or not name.isprintable():
        raise ValueError("测试名称应为 1 到 60 个可显示字符")
    steps = actions(items)
    if not steps:
        raise ValueError("测试流程至少需要一个动作")
    Program(gaps=(steps,)).validate_budget(1)
    return bind_plan(name, steps, aliases, mapping, test_tower=True)


def bind_plan(name, steps, aliases, mapping, *, test_tower=False):
    # I/O-only jobs can pulse a camera light directly. Inspection workflows
    # still enforce the matching light/capture block in Signals.bind.
    bound = Signals(mapping, aliases, test_tower=test_tower).bind_actions(steps)
    inputs, outputs = {}, {}
    for step in walk(bound):
        if step.kind in INPUTS:
            inputs[step.name] = mapping.get_input(step.name)
        elif step.name:
            outputs[step.name] = mapping.get_output(step.name)
    return TestPlan(name, bound, tuple(inputs.values()), tuple(outputs.values()))


class SimulatedIO:
    """Input events can be toggled from the UI while the worker waits."""
    def __init__(self, levels):
        self.levels = levels
        self.outputs = {}

    def read_input(self, name):
        return self.levels[name].is_set()

    def read_output(self, name):
        return self.outputs.get(name, False)

    def set_output(self, name, on):
        self.outputs[name] = on


class _TestIO:
    def __init__(self, io, changed, log):
        self.io, self.changed, self.log = io, changed, log
        self.last = {}

    def read_input(self, name):
        value = self.io.read_input(name)
        if self.last.get(name) != value:
            self.last[name] = value
            self.log(f"{name}  →  {'有效' if value else '无效'}")
        return value

    def set_output(self, name, on):
        self.io.set_output(name, on)
        self.changed(name, on)


def run_test(plan, io, stop, log, changed, *, guard=None):
    """Execute the same delays and branches in both modes, always release owned outputs."""
    cycle = CycleIO(None, _TestIO(io, changed, log), stop, log, None, guard=guard)
    try:
        cycle.check()
        for cfg in plan.outputs:
            if io.read_output(cfg.name):
                raise RuntimeError(f"DO{cfg.channel} {cfg.name} 已开启，请先确认并关闭占用的输出")
        cycle.run(plan.steps)
    finally:
        cycle.close()

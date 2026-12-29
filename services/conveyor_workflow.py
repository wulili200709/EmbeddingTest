"""Closed vocabulary for a conveyor rehearsal. Nothing here opens a device."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from common.app_paths import packaged_embedding_test_root
from devices.io_mapping import IoChannelConfig, IoMapping
from domain.conveyor_components import Checkpoint
from domain.conveyor_line import ConveyorConfig, ConveyorLineController

from .inspection_workflow import _fields, _load, read_text
from .workflow_io import signal_name

MAPPING = "io_mapping_conveyor.json"
PARAMETERS = "conveyor_control.json"
CAMERA = "camera_trigger_sensor"
REJECT = "reject_position_sensor"
GOOD = "good_outlet_sensor"
WASTE = "waste_outlet_sensor"
JAM = "end_test_sensor"
VALVE = "waste_removal"
CORE = {
    "拍照入队": CAMERA, "按结果分流": REJECT, "良品出口确认": GOOD,
    "废料出口检测": WASTE, "堵料报警": JAM,
}
# These faults originate in the controller. The draft only supplies operator text.
FAULT_SIGNALS = {
    "FIFO_UNDERFLOW": REJECT, "ITEM_ARRIVAL_TIMEOUT": REJECT,
    "RESULT_NOT_READY": REJECT, "GOOD_OUTLET_TIMEOUT": GOOD,
    "WASTE_OUTLET_TIMEOUT": WASTE, "REJECT_FAILED_WRONG_OUTLET": GOOD,
    "JAM_DETECTED": JAM,
}


def defaults():
    return packaged_embedding_test_root(__file__) / "config" / "defaults"


def example() -> str:
    return read_text(defaults() / "workflows" / "conveyor.yaml")


def _spare(name):
    return name.startswith(("reserved_in_", "virtual_in_"))


@dataclass(frozen=True)
class Station:
    label: str
    channel: IoChannelConfig
    edge: str
    action: str
    timeout_ms: int = 0
    help_text: str = ""

    @property
    def port(self):
        return f"DI{self.channel.channel}"

    @property
    def polarity(self):
        return "高" if self.channel.active_high else "低"

    def checkpoint(self):
        return Checkpoint(self.channel.name, self.timeout_ms, self.edge == "变为有效")


@dataclass(frozen=True)
class ConveyorWorkflow:
    name: str
    mapping: IoMapping
    config: ConveyorConfig
    stations: dict[str, Station]
    guides: dict[str, tuple[str, tuple[str, ...]]]
    valve_label: str

    def points_before(self, target):
        result = []
        for name, station in self.stations.items():
            if name == target:
                return tuple(result)
            if name == REJECT:
                result.clear()
            if station.action == "到位确认":
                result.append(station)
        raise ValueError("缺少确认点的下游工位")

    def free_inputs(self):
        return [self.mapping.get_input(name) for name in self.mapping.di_names()
                if _spare(name) and name not in self.stations]

    def controller(self, **callbacks):
        return ConveyorLineController(
            config=self.config,
            before_reject=tuple(s.checkpoint() for s in self.points_before(REJECT)),
            before_good=tuple(s.checkpoint() for s in self.points_before(GOOD)),
            **callbacks,
        )


def _text(value, title, maximum=120):
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or not value.isprintable()):
        raise ValueError(f"{title} 应为 1 到 {maximum} 个可显示字符")
    return value


def _guides(alarms):
    if not isinstance(alarms, dict) or set(alarms) != set(FAULT_SIGNALS):
        raise ValueError("异常处理请保留示例中的报警代码。新增到位点的排查方法填在对应点位下")
    result = {}
    for code, guide in alarms.items():
        message, checks = _fields(guide, code, "提示", "排查")
        if not isinstance(checks, list) or not 1 <= len(checks) <= 5:
            raise ValueError(f"{code} 排查请填写 1 到 5 条说明")
        result[code] = (_text(message, code, 60), tuple(_text(x, code) for x in checks))
    return result


def _ports(mapping, definitions):
    if not isinstance(definitions, dict):
        raise ValueError("信号定义应为名称到 DI 或 DO 点位的字典")
    available = {}
    for prefix, names, getter in (("DI", mapping.di_names(), mapping.get_input),
                                  ("DO", mapping.do_names(), mapping.get_output)):
        for name in names:
            cfg = getter(name)
            key = f"{prefix}{cfg.channel}"
            if key in available or not 0 <= cfg.channel <= 15:
                raise ValueError(f"皮带线点位表 {key} 重复或超出范围")
            available[key] = cfg
    signals = {}
    used = set()
    for label, port in definitions.items():
        signal_name(label)
        if not isinstance(port, str) or port not in available:
            raise ValueError(f"信号「{label}」的点位不存在，请查看皮带线点位表")
        if port in used:
            raise ValueError(f"{port} 重复使用，请为「{label}」选择独立点位")
        used.add(port)
        signals[label] = available[port]
    return signals


def _stations(steps, signals, config):
    if not isinstance(steps, list):
        raise ValueError("检测流程应为点位列表")
    stages = {}
    actions = []
    for index, item in enumerate(steps, 1):
        path = f"检测流程第 {index} 项"
        extra = isinstance(item, dict) and item.get("执行") == "到位确认"
        fields = ("信号", "触发", "执行")
        if extra:
            fields += ("超时毫秒", "排查")
        label, edge, action, *options = _fields(item, path, *fields)
        if not isinstance(label, str) or label not in signals:
            raise ValueError(f"{path} 未找到信号「{label}」，请先在信号定义中填写")
        channel = signals.pop(label)
        name = channel.name
        if extra:
            if not _spare(name):
                raise ValueError(f"「{label}」仅可使用备用或虚拟输入，不能占用固定点位")
            if actions not in (["拍照入队"], ["拍照入队", "按结果分流"]):
                raise ValueError("到位确认须放在拍照与分流之间，或分流与良品出口之间")
            if edge not in ("变为有效", "变为无效"):
                raise ValueError(f"「{label}」触发应为变为有效或变为无效")
            timeout, checks = options
            limit = (config.front_to_reject_max_run_ms if len(actions) == 1
                     else config.good_outlet_arrival_max_run_ms)
            if type(timeout) is not int or not config.debounce_ms < timeout < limit:
                raise ValueError(f"「{label}」超时毫秒应大于去抖时间 {config.debounce_ms} 且小于整段上限 {limit}")
            station = Station(label, channel, edge, action, timeout, _text(checks, f"{label} 排查"))
        else:
            if not isinstance(action, str) or action not in CORE:
                raise ValueError(f"{path} 仅支持到位确认、{'、'.join(CORE)}")
            if name != CORE[action]:
                raise ValueError(f"「{label}」与「{action}」点位不符，请核对皮带线点位表")
            expected = "持续有效" if name == JAM else "变为有效"
            if edge != expected:
                raise ValueError(f"「{label}」触发须为「{expected}」")
            actions.append(action)
            station = Station(label, channel, edge, action)
        stages[name] = station
    if actions != list(CORE):
        raise ValueError(f"保留以下标准动作及顺序，{' → '.join(CORE)}")
    return stages


def compile_workflow(data) -> ConveyorWorkflow:
    version, device, definitions, steps, result, alarms = _fields(
        data, "皮带工位", "格式版本", "设备", "信号定义", "检测流程", "结果处理", "异常处理")
    name, kind, mapping_file, control_file = _fields(device, "设备", "名称", "类型", "IO映射", "皮带参数")
    if (version, kind, mapping_file, control_file) != (1, "皮带工位", MAPPING, PARAMETERS):
        raise ValueError(f"皮带工位须使用格式版本 1、{MAPPING} 和 {PARAMETERS}")
    _text(name, "设备名称", 60)
    try:
        mapping = IoMapping.from_json_file(defaults() / MAPPING)
        config = ConveyorConfig.from_json_file(defaults() / PARAMETERS)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"无法读取皮带线示例配置，{exc}") from exc
    missing = (set(ConveyorLineController.CONTROL_OUTPUTS) - set(mapping.do_names()))
    missing.update((set(CORE.values()) | {"safety_ok", "start_button", "stop_button",
                                          "door_closed", "door_upper_closed"}) - set(mapping.di_names()))
    if missing:
        raise ValueError(f"皮带线点位表缺少必要信号，{'、'.join(sorted(missing))}")
    signals = _ports(mapping, definitions)
    stages = _stations(steps, signals, config)
    ok, ng = _fields(result, "结果处理", "OK", "NG")
    valve, mode = _fields(ng, "NG", "气吹剔除", "验证")
    if ok != "放行" or not isinstance(valve, str) or valve not in signals or signals.pop(valve).name != VALVE:
        raise ValueError("OK 须放行，NG 须使用点位表中的剔除气阀")
    if signals:
        raise ValueError(f"信号定义有未使用的点位，{'、'.join(signals)}")
    if mode not in ("跟随设备", "逐件确认"):
        raise ValueError("NG 验证请选择跟随设备或逐件确认")
    if mode == "逐件确认":
        config = replace(config, waste_outlet_confirmation_enabled=True)
    return ConveyorWorkflow(name, mapping, config, stages, _guides(alarms), valve)


def add_checkpoint(source, *, label, port, target, edge, timeout, checks):
    """Insert into block YAML without losing comments, user spelling or key order."""
    import json
    from .inspection_workflow import parse_for_editor
    workflow = parse_for_editor(source)
    if not isinstance(workflow, ConveyorWorkflow) or target not in (REJECT, GOOD):
        raise ValueError("请先选择皮带线示例和插入位置")
    if not re.fullmatch(r"[\w\u4e00-\u9fff-]{1,24}", label):
        raise ValueError("点位名称可用中文、字母、数字、下划线或短横线，最多 24 字")
    if port not in [f"DI{cfg.channel}" for cfg in workflow.free_inputs()]:
        raise ValueError("请选择未使用的备用或虚拟输入")
    root = {key.value: node for key, node in _load(source, nodes=True).value}
    definitions, steps = root["信号定义"], root["检测流程"]
    item = steps.value[list(workflow.stations).index(target)]
    start = source.rfind("\n", 0, item.start_mark.index) + 1
    prefix = source[start:item.start_mark.index]
    if definitions.flow_style or steps.flow_style or not re.fullmatch(r" *- +", prefix):
        raise ValueError("自动添加点位需要示例中的分行列表格式，当前草稿可手动编辑")
    key = json.dumps(label, ensure_ascii=False)
    help_text = json.dumps(checks, ensure_ascii=False)
    indent = " " * len(prefix)
    block = f"{prefix}信号: {key}\n" + "".join(
        f"{indent}{field}: {value}\n" for field, value in (
            ("触发", edge), ("执行", "到位确认"), ("超时毫秒", timeout), ("排查", help_text)))
    where = definitions.start_mark
    edits = [(start, block), (where.index, f"{key}: {port}\n" + " " * where.column)]
    for pos, addition in sorted(edits, reverse=True):
        source = source[:pos] + addition + source[pos:]
    parse_for_editor(source)
    return source

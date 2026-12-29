"""Small, closed YAML vocabulary for one product's inspection cycle."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from common.app_paths import packaged_embedding_test_root
from common.camera_roles import CAMERA_ROLES
from common.safe_io import atomic_write_text

from .workflow_io import Program, Rehearsal, actions, signal_name

FILENAME = "workflow.yaml"
MAX_BYTES = 64 * 1024
TRIGGERS = {
    "foot_switch": "脚踏信号上升沿",
    "start_then_pedal": "面板启动后等待检测触发",
    "start_or_pedal": "绿钮或脚踏触发单件",
}
BOX = "等待NG入盒确认"
LOCK = "按配置执行NG锁定"
DEVICE_TIMING = "跟随设备"


def _timing_preview(action, fixed_ms, device_ms):
    if fixed_ms is not None:
        return f"{action}  {fixed_ms} ms"
    if action == "蜂鸣器鸣响" and device_ms == 0:
        return "蜂鸣器  本机关闭"
    value = "" if device_ms is None else f"  {device_ms} ms"
    return f"{action}  {DEVICE_TIMING}{value}"


def read_text(path: Path) -> str:
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("流程文件不能超过 64 KB")
    return data.decode("utf-8-sig")


def example(axis: bool) -> str:
    folder = packaged_embedding_test_root(__file__) / "config" / "defaults" / "workflows"
    return read_text(folder / ("axis.yaml" if axis else "normal.yaml"))


def io_example() -> str:
    return read_text(packaged_embedding_test_root(__file__) / "config" / "defaults" / "workflows" / "io.yaml")


def io_product_example(mapping) -> str:
    names = mapping.do_names()
    for a, b in (("reserve_1", "reserve_2"), ("reserved_out_1", "reserved_out_2"),
                 ("light_cam2", "light_cam3"), ("light_cam1", "light_cam2")):
        if a in names and b in names:
            return f"""# 切到运行界面后，踩一次脚踏执行一轮。时间单位为毫秒。
格式版本: 1
名称: 双灯依次点亮
触发: 脚踏开关
信号别名:
  一号灯: {a}
  二号灯: {b}

流程:
  - 输出脉冲: {{信号: 一号灯, 时长: 1000}}
  - 延时: 500
  - 开启: 二号灯
  - 延时: 2000
  - 关闭: 二号灯
"""
    from .io_test import example as single_light
    return "# 未找到成对的示例输出，以下为同一盏灯亮两次。\n" + product_source(single_light(mapping))


def active_source(product: Path) -> str | None:
    try:
        return read_text(product / FILENAME)
    except FileNotFoundError:
        return None


def save_product(product: Path, source: str | None, previous: str | None) -> Path | None:
    """Keep each prior revision. A disabled product has no active file."""
    if source is not None:
        parse(source)
    if not product.is_dir() or active_source(product) != previous:
        raise ValueError("产品或流程已在外部更改，请重新打开流程窗口")
    path = product / FILENAME
    backup = None
    if previous is not None:
        backup = product / "workflow_history" / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".yaml")
        backup.parent.mkdir(exist_ok=True)
        if source is None:
            path.rename(backup)
            return backup
        atomic_write_text(backup, previous)
    if source is not None:
        atomic_write_text(path, source)
    return backup


@dataclass(frozen=True)
class Workflow:
    io_only = False
    name: str
    axis: bool
    trigger: str
    roles: tuple[str, ...]
    green_ms: int | None
    red_ms: int | None
    buzzer_ms: int | None
    ng_action: str
    edge: str = "上升沿"
    program: Program = Program()

    @property
    def has_actions(self):
        return any(self.program.groups()) or bool(self.program.light_delays)

    @property
    def motion_mode(self):
        if not self.axis:
            return "disabled"
        return "simulation" if self.trigger == "foot_switch" else "servo"

    def ordered_roles(self, enabled) -> list[str]:
        enabled = list(enabled)
        if not enabled or len(set(enabled)) != len(enabled):
            raise ValueError("当前产品没有有效且不重复的检测通道")
        selected = [role for role in self.roles if role in enabled]
        if len(selected) != len(enabled) or (not self.axis and len(selected) != len(self.roles)):
            raise ValueError(f"流程通道与产品不匹配，产品启用 {', '.join(enabled)}")
        return selected

    def order_channels(self, channels, enabled):
        ordered = self.ordered_roles(enabled)
        by_role = {c["role"]: c for c in channels}
        if len(channels) != len(ordered) or set(by_role) != set(ordered):
            raise ValueError("采集方案与流程通道不一致")
        return [by_role[role] for role in ordered]

    def show_result(self, tower, ok):
        if ok:
            tower.show_ok(flash_ms=self.green_ms)
        else:
            tower.show_ng(flash_ms=self.red_ms, buzzer_ms=self.buzzer_ms)

    def preview(self, ok: bool, enabled=None, routes=None, points=None, park=None, inputs=None,
                tower_settings=None) -> list[str]:
        roles = self.roles if enabled is None else self.ordered_roles(enabled)
        view = Rehearsal(inputs)
        p = self.program
        view.add(TRIGGERS[self.trigger] if self.axis or self.trigger == "foot_switch"
                 else f"{self.trigger}  {self.edge}")
        if self.axis:
            view.add("双轴准备")
            view.run(p.gaps[0])
        for i, role in enumerate(roles):
            if self.axis:
                position = f"  {points[role]}" if points else ""
                view.add(f"{role}  移动到示教点{position}", f"{role}  等待定位完成")
                view.run(p.positioned)
            else:
                view.run(p.gaps[i])
            route = (routes or {}).get(role, "按通道方案打光")
            if not self.axis and len(p.gaps[i]) >= 2:
                on, delay = p.gaps[i][-2:]
                if on.kind == "输出开启" and delay.kind == "延时" and (
                        on.name.startswith("light_cam") or on.name.endswith("光源")):
                    route = (routes or {}).get(role, "光源已开启")
            view.add(f"{role}  {route}、拍照检测")
            view.run(p.captured)
        if self.axis:
            view.run(p.gaps[1])
            if points is None:
                view.add("按产品配置返回避让点（启用时）")
            elif park is not None:
                view.add(f"返回避让点  {park}")
        view.run(p.gaps[-1])
        view.add("汇总结果  ·  " + ("OK" if ok else "NG"), "保存记录")
        view.run(p.saved)
        settings = tower_settings or {}
        if ok:
            view.add(_timing_preview("绿灯闪烁", self.green_ms, settings.get("ok_flash_ms")))
            view.run(p.ok)
        else:
            view.add(_timing_preview("红灯闪烁", self.red_ms, settings.get("ng_flash_ms")))
            view.add(_timing_preview("蜂鸣器鸣响", self.buzzer_ms, settings.get("ng_buzzer_ms")))
            view.run(p.ng)
            view.add(self.ng_action)
            view.run(p.confirmed)
        return view.finish()


def _load(source, *, nodes=False):
    if len(source.encode("utf-8")) > MAX_BYTES:
        raise ValueError("流程文件不能超过 64 KB")
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("缺少 PyYAML，请按 requirements.txt 安装依赖") from exc

    class Loader(yaml.SafeLoader):
        depth = 0
        remaining = 512

        def compose_node(self, parent, index):
            event = self.peek_event()
            if event.anchor is not None or getattr(event, "tag", None):
                raise ValueError(f"第 {event.start_mark.line + 1} 行不支持锚点、别名或类型标签")
            self.depth += 1
            self.remaining -= 1
            if self.depth > 12 or self.remaining < 0:
                raise ValueError("流程层级或条目过多")
            node = super().compose_node(parent, index)
            self.depth -= 1
            if node.tag not in ("tag:yaml.org,2002:str", "tag:yaml.org,2002:int",
                                "tag:yaml.org,2002:map", "tag:yaml.org,2002:seq"):
                raise ValueError(f"第 {node.start_mark.line + 1} 行只支持文本、整数、字典或列表")
            if node.tag.endswith(":int") and (not node.value.isdecimal() or node.value.startswith("0")):
                raise ValueError(f"第 {node.start_mark.line + 1} 行请使用不带前导零的十进制正整数")
            return node

        def construct_mapping(self, node, deep=False):
            result = {}
            for key, value in node.value:
                field = self.construct_object(key)
                if not isinstance(field, str) or field in result:
                    raise ValueError(f"第 {key.start_mark.line + 1} 行的字段名无效或重复，{field}")
                result[field] = self.construct_object(value, deep=deep)
            return result

    try:
        if nodes:
            return yaml.compose(source, Loader=Loader)
        return yaml.load(source, Loader=Loader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"第 {mark.line + 1} 行第 {mark.column + 1} 列" if mark else ""
        raise ValueError(f"YAML {where} 格式错误，请检查冒号和缩进") from exc


def timing_value_span(source, action):
    """Locate a result value by YAML path, even with comments or quoted keys."""
    def field(node, key):
        if getattr(node, "id", None) == "mapping":
            return next((v for k, v in node.value if k.value == key), None)

    result = field(_load(source, nodes=True), "结果处理")
    branch = "OK" if action == "绿灯闪烁" else "NG"
    steps = field(result, branch)
    if getattr(steps, "id", None) == "sequence":
        for step in steps.value:
            value = field(step, action)
            if value is not None and value.id == "scalar":
                return branch, value.start_mark.index, value.end_mark.index
    return None


def _fields(obj, path, *keys):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(f"{path} 应包含且只包含 {'、'.join(keys)}")
    return [obj[k] for k in keys]


def _duration(item, key):
    value, = _fields(item, "结果处理", key)
    if value == DEVICE_TIMING:
        return None
    if type(value) is not int or not 10 <= value <= 10000:
        raise ValueError(f"{key} 请填 10 到 10000 之间的整数（毫秒）或「{DEVICE_TIMING}」")
    return value


def take_aliases(data):
    aliases = data.pop("信号别名", {})
    if not isinstance(aliases, dict):
        raise ValueError("信号别名应为名称到映射键的字典")
    return tuple((signal_name(k), signal_name(v, allow_do=True)) for k, v in aliases.items())


@dataclass(frozen=True)
class IOProduct:
    """One external edge runs one I/O sequence. No camera or inspection result."""
    name: str
    trigger: str
    edge: str
    program: Program
    io_only = True
    axis = False
    motion_mode = "disabled"
    has_actions = True

    def preview(self, ok=None, *, inputs=None):
        view = Rehearsal(inputs)
        view.add(f"等待触发  {self.trigger}  {self.edge}")
        view.run(self.program.gaps[0])
        return view.finish()

    def bind(self, mapping, profile):
        from .io_test import bind_plan
        from .workflow_io import Signals
        trigger = Signals(mapping, self.program.aliases).trigger(self)
        if profile == "axis" and trigger != "foot_switch":
            raise ValueError("双轴工位的纯 I/O 流程仅支持脚踏开关上升沿")
        if profile not in ("axis", "legacy"):
            raise ValueError("设备接线类型无效")
        plan = bind_plan(self.name, self.program.gaps[0], self.program.aliases, mapping)
        return mapping.get_input(trigger), plan


def product_source(source):
    """Only an explicit editor import/enable converts an independent test to a pedal job."""
    if "测试流程" not in source:
        return source
    data = _load(source)
    if not isinstance(data, dict) or "测试流程" not in data:
        return source
    if set(data) - {"格式版本", "名称", "信号别名", "测试流程"} or data.get("格式版本") != 1:
        raise ValueError("独立测试文件须包含格式版本 1、名称、测试流程，可选信号别名")
    import yaml
    data["触发"] = "脚踏开关"
    data["流程"] = data.pop("测试流程")
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False)


def _io_product(data):
    aliases = take_aliases(data)
    if data.pop("格式版本", 1) != 1:
        raise ValueError("仅支持格式版本 1")
    name, trigger, items = _fields(data, "纯 I/O 流程", "名称", "触发", "流程")
    if not isinstance(name, str) or not name.strip() or len(name) > 60 or not name.isprintable():
        raise ValueError("流程名称应为 1 到 60 个可显示字符")
    edge = "上升沿"
    if isinstance(trigger, dict):
        trigger, edge = _fields(trigger, "触发", "信号", "方式")
    signal_name(trigger)
    if edge not in ("上升沿", "下降沿"):
        raise ValueError("触发方式应为上升沿或下降沿")
    steps = actions(items)
    if not steps:
        raise ValueError("纯 I/O 流程至少需要一个动作")
    program = Program(gaps=(steps,), aliases=aliases)
    program.validate_budget(1)
    return IOProduct(name, trigger, edge, program)


def parse_for_editor(source: str):
    """Only the offline editor can instantiate the conveyor test rig."""
    return _parse_document(_load(source), rehearsal=True)


def parse(source: str) -> Workflow | IOProduct:
    return _parse_document(_load(source), rehearsal=False)


def _parse_document(data, *, rehearsal):
    if (isinstance(data, dict) and isinstance(data.get("设备"), dict)
            and data["设备"].get("类型") == "皮带工位"):
        if not rehearsal:
            raise ValueError("皮带工位仅支持离线测试，不能作为手工线或双轴产品流程启用")
        from .conveyor_workflow import compile_workflow
        return compile_workflow(data)
    if isinstance(data, dict) and "流程" in data:
        return _io_product(data)
    if not isinstance(data, dict) or not isinstance(data.get("设备"), dict):
        raise ValueError("请填写设备和检测流程，或选择「设备动作控制」配置触发与流程")
    axis = data["设备"].get("类型") == "双轴工位"
    aliases = take_aliases(data)
    version, device, run, steps, result = _fields(
        data, "顶层", "格式版本", "设备", "运行" if axis else "触发", "检测流程", "结果处理"
    )
    if version != 1:
        raise ValueError("仅支持格式版本 1")
    name = device.get("名称")
    if not isinstance(name, str) or not name.strip() or len(name) > 60:
        raise ValueError("设备名称应为 1 到 60 个字符")
    if not isinstance(steps, list) or "汇总结果" not in steps:
        raise ValueError("检测流程须依次汇总结果、保存记录")
    end = steps.index("汇总结果")
    if steps[end + 1:end + 2] != ["保存记录"]:
        raise ValueError("汇总结果之后须保存记录")
    saved = actions(steps[end + 2:])
    steps = steps[:end]
    edge = "上升沿"
    positioned = captured = ()
    if axis:
        _fields(device, "设备", "名称", "类型", "IO映射", "轴参数")
        trigger, roles = _fields(run, "运行", "触发模式", "通道顺序")
        if not isinstance(trigger, str) or trigger not in TRIGGERS:
            raise ValueError("未知双轴触发模式")
        mapping = "io_mapping.json" if trigger == "foot_switch" else "io_mapping_axis.json"
        if device["IO映射"] != mapping or device["轴参数"] != "motion_axes.json":
            raise ValueError(f"该模式须引用 {mapping} 和 motion_axes.json")
        loops = [i for i, item in enumerate(steps) if isinstance(item, dict) and "遍历通道" in item]
        if (steps[:1] != ["双轴准备"] or len(loops) != 1 or "按产品配置返回避让点" not in steps
                or steps.index("按产品配置返回避让点") <= loops[0]):
            raise ValueError("请保留双轴准备、遍历通道和按产品配置返回避让点的顺序")
        loop, park = loops[0], steps.index("按产品配置返回避让点")
        target, body = _fields(steps[loop], "双轴循环", "遍历通道", "执行")
        capture = {"按通道方案拍照检测": "当前通道"}
        if (target != "当前产品启用通道" or not isinstance(body, list)
                or body[:2] != [{"移动到示教点": "当前通道"}, "等待定位完成"] or body.count(capture) != 1):
            raise ValueError("请保留移动到示教点、等待定位完成和按通道方案拍照检测的顺序")
        i = body.index(capture)
        positioned, captured = actions(body[2:i]), actions(body[i + 1:])
        gaps = [actions(steps[1:loop]), actions(steps[loop + 1:park]), actions(steps[park + 1:])]
    else:
        _fields(device, "设备", "名称", "类型", "IO映射")
        if device["类型"] != "普通工位" or device["IO映射"] != "io_mapping.json":
            raise ValueError("普通工位须引用 io_mapping.json，设备类型仅支持普通工位和双轴工位")
        trigger, edge = _fields(run, "触发", "信号", "方式")
        signal_name(trigger)
        if edge not in ("上升沿", "下降沿") or (trigger == "foot_switch" and edge != "上升沿"):
            raise ValueError("普通输入支持上升沿或下降沿，脚踏仅支持上升沿")
        roles, gaps, start = [], [], 0
        for i, step in enumerate(steps):
            if isinstance(step, dict) and "拍照检测" in step:
                roles.append(_fields(step, f"检测流程第 {i + 1} 步", "拍照检测")[0])
                gaps.append(actions(steps[start:i]))
                start = i + 1
        gaps.append(actions(steps[start:]))
    if (not isinstance(roles, list) or not roles or any(r not in CAMERA_ROLES for r in roles)
            or len(set(roles)) != len(roles)):
        raise ValueError("请选择 cam1 到 cam4 中的通道，至少一个且不能重复")
    ok, ng = _fields(result, "结果处理", "OK", "NG")
    if not isinstance(ok, list) or not ok:
        raise ValueError("OK 分支须配置绿灯闪烁")
    if not isinstance(ng, list) or sum(a in (BOX, LOCK) for a in ng) != 1:
        raise ValueError(f"NG 分支须包含蜂鸣器及「{BOX}」或「{LOCK}」")
    lock_index = next(i for i, a in enumerate(ng) if a in (BOX, LOCK))
    red = bool(ng and isinstance(ng[0], dict) and "红灯闪烁" in ng[0])
    if lock_index <= int(red) or (ng[lock_index] == LOCK and lock_index != len(ng) - 1):
        raise ValueError("NG 分支先配置蜂鸣器，仅等待入盒确认后可继续执行 I/O 动作")
    program = Program(tuple(gaps), positioned, captured, saved, actions(ok[1:]),
                      actions(ng[1 + int(red):lock_index]), actions(ng[lock_index + 1:]), aliases)
    program.validate_budget(len(roles))
    return Workflow(name, axis, trigger, tuple(roles), _duration(ok[0], "绿灯闪烁"),
                    _duration(ng[0], "红灯闪烁") if red else None,
                    _duration(ng[int(red)], "蜂鸣器鸣响"), ng[lock_index], edge, program)


def generate(roles, *, axis, trigger, require_box):
    data = _load(example(axis))
    import yaml

    class DraftDumper(yaml.SafeDumper):
        def increase_indent(self, flow=False, indentless=False):
            return super().increase_indent(flow, False)

        def represent_sequence(self, tag, sequence, flow_style=None):
            if sequence and all(item in CAMERA_ROLES for item in sequence):
                flow_style = True
            return super().represent_sequence(tag, sequence, flow_style)

    if axis:
        data["运行"] = {"触发模式": trigger, "通道顺序": list(roles)}
        if trigger == "foot_switch":
            data["设备"].update(名称="模拟双轴检测机", IO映射="io_mapping.json")
    else:
        data["设备"]["名称"] = "普通检测机"
        data["检测流程"] = [{"拍照检测": role} for role in roles] + ["汇总结果", "保存记录"]
    data["结果处理"]["NG"][-1] = BOX if require_box else LOCK
    source = yaml.dump(data, Dumper=DraftDumper, allow_unicode=True, sort_keys=False)
    parse(source)
    return source

"""Bind the product's workflow to the existing hardware profile without changing it."""
from dataclasses import replace
from pathlib import Path

from common.app_paths import packaged_embedding_test_root
from devices.io_mapping import IoMapping
from services.inspection_workflow import BOX, active_source, generate, parse
from services.workflow_io import CycleIO, Signals
from services.machine_io import mapping_path
from .motion import settings_for_runtime


def _mapping(runtime):
    current = getattr(getattr(runtime, "_io_controller", None), "mapping", None)
    if current is not None:
        return current
    return IoMapping.from_json_file(mapping_path(packaged_embedding_test_root(__file__), runtime.io_profile))


def generate_for_product(runtime):
    mode = settings_for_runtime(runtime).automatic_mode()
    mapping = _mapping(runtime)
    return generate(runtime._required_roles(), axis=mode != "disabled",
                    trigger=mapping.axis_trigger_mode if runtime.io_profile == "axis" else "foot_switch",
                    require_box=runtime._lock_on_ng and "ng_box" in mapping.di_names())


def preview_routes(runtime, roles):
    from .capture_channels import runtime_capture_plan, light_output_index
    plan = runtime_capture_plan(runtime, configured_roles=roles)
    if not plan.uses_channel_mapping:
        return {}
    routes = {}
    for channel in plan.channels_for_roles(roles):
        light = 1 if runtime.io_profile == "axis" else light_output_index(channel.to_mapping())
        routes[channel.role] = f"物理 {channel.physical_role} · 光源 {light}"
    return routes


def _validated(runtime, workflow, roles):
    if workflow.io_only:
        raise ValueError("当前产品是纯 I/O 流程，请进入运行界面等待外部触发")
    ordered = workflow.ordered_roles(roles)
    store = settings_for_runtime(runtime)
    mode = store.automatic_mode()
    required_mode = workflow.motion_mode
    profile = "axis" if required_mode == "servo" else "legacy"
    if runtime.io_profile != profile or mode != required_mode:
        kind = {"simulation": "普通接线和模拟轴", "disabled": "普通接线和关闭轴定位",
                "servo": "双轴接线和实体双轴定位"}[required_mode]
        raise ValueError(f"此流程需要{kind}，请按当前产品生成配置")
    mapping = _mapping(runtime)
    if profile == "axis" and workflow.trigger != mapping.axis_trigger_mode:
        raise ValueError("流程触发模式与双轴面板的 I/O 映射不一致")
    signals = Signals(mapping, workflow.program.aliases)
    trigger = signals.trigger(workflow) if profile == "legacy" else workflow.trigger
    if workflow.ng_action == BOX and (not runtime._lock_on_ng or "ng_box" not in mapping.di_names()):
        raise ValueError("等待入盒需要启用 NG 锁定并映射 ng_box")
    lights = []
    if workflow.has_actions and not workflow.axis:
        from common.camera_roles import camera_index_for_role
        from .capture_channels import runtime_capture_plan, light_output_index
        plan = runtime_capture_plan(runtime, configured_roles=ordered)
        if plan.uses_channel_mapping:
            channels = [c.to_mapping() for c in plan.channels_for_roles(ordered)]
            lights = [(c["role"], light_output_index(c)) for c in workflow.order_channels(channels, ordered)]
        else:
            lights = [(role, camera_index_for_role(role)) for role in ordered]
    program = signals.bind(workflow.program, lights)
    return replace(workflow, trigger=trigger, program=program), ordered


def validate_product(runtime, workflow, roles):
    return _validated(runtime, workflow, roles)[1]


def cycle_io(runtime, workflow, origin=None):
    if not workflow or not workflow.has_actions:
        return None
    io = getattr(runtime, "_io_controller", None)
    program = workflow.program
    needs_board = bool(program.light_delays) or any(
        a.kind != "延时" for group in program.groups() for a in group)
    if needs_board and (io is None or not io.is_open):
        raise ValueError("流程使用 I/O 信号，请先连接 I/O 板")
    if origin is not None and not workflow.axis and program.gaps[0]:
        first = program.gaps[0][0]
        if (first.kind == "等待输入" and first.name == workflow.trigger
                and first.state == (workflow.edge == "上升沿")):
            program = replace(program, gaps=(program.gaps[0][1:], *program.gaps[1:]))
    return CycleIO(program, io, getattr(runtime, "_axis_stop_requested", None),
                   runtime.logAppended.emit, runtime._permission_manager)


def trigger_origin(runtime, event):
    """Take a snapshot on the DI thread so an old edge cannot run a new draft."""
    directory = Path(runtime._session.product_dir)
    source = active_source(directory)
    name, edge = "foot_switch", "上升沿"
    if source is not None:
        workflow = parse(source)
        if workflow.io_only or workflow.motion_mode == "servo":
            return None
        name = Signals(_mapping(runtime), workflow.program.aliases).trigger(workflow)
        edge = workflow.edge
    if event.name == name and event.edge == ("rising" if edge == "上升沿" else "falling"):
        return directory, source, name, edge
    return None


def product_preview(runtime, workflow):
    if workflow.io_only:
        workflow.bind(_mapping(runtime), runtime.io_profile)
        return {}
    ordered = validate_product(runtime, workflow, runtime._required_roles())
    points = park = None
    if workflow.axis:
        from services.automatic_motion import read_position_plan
        _, points, park = read_position_plan(settings_for_runtime(runtime), ordered,
                                             simulated=workflow.motion_mode == "simulation")
    return dict(enabled=ordered, routes=preview_routes(runtime, ordered), points=points, park=park,
                tower_settings=getattr(runtime, "_tower_light_settings", None))


def resolve_workflow(runtime, roles, origin=None):
    directory = getattr(getattr(runtime, "_session", None), "product_dir", None)
    if not isinstance(directory, (Path, str)) or not directory:
        return None, roles
    source = active_source(Path(directory))
    if origin and origin[:2] != (Path(directory), source):
        raise ValueError("产品或流程发生变化，已忽略旧触发")
    if source is None:
        return None, roles
    try:
        workflow, ordered = _validated(runtime, parse(source), roles)
        if origin and origin[2:] != (workflow.trigger, workflow.edge):
            raise ValueError("触发信号已更改")
    except (ValueError, OSError) as exc:
        raise ValueError(f"产品检测流程无效，{exc}") from exc
    return workflow, ordered

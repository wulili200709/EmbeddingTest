"""Opt-in product positioning. Legacy products never instantiate a drive."""
from contextlib import nullcontext
from pathlib import Path
import threading

from common.app_paths import writable_embedding_test_root
from services.manual_motion import ManualMotion, MotionSettingsStore
from services.automatic_motion import AutomaticMotionCycle, MotionProgress
from .capture_channels import runtime_capture_plan


def motion_for_runtime(runtime):
    motion = getattr(runtime, "_axis_motion", None)
    if motion is None:
        motion = ManualMotion()
        runtime._axis_motion = motion
    return motion


def settings_for_runtime(runtime):
    return MotionSettingsStore(
        writable_embedding_test_root(__file__) / "config" / "motion_axes.json",
        Path(runtime._session.product_dir),
    )


def begin_manual_motion(runtime):
    """Exclude trigger dispatch for both teaching and operator-initiated alarm reset."""
    panel = getattr(runtime, "_axis_panel", None)
    # Match AxisPanel.accept's lock order. Keep the safety poller running.
    with (panel.lock if panel else nullcontext()), runtime._trigger_lock:
        future = runtime._trigger_future
        if runtime._manual_motion_active:
            return "双轴操作进行中，请先关闭当前操作窗口。"
        if panel and (panel.active or panel.running or panel.inspecting):
            return "双轴自动运行中，请先停止自动运行并等待本轮检测结束。无需断开相机或 I/O。"
        if runtime._busy or (future is not None and not future.done()):
            return "检测正在进行，请等待本轮检测结束后再操作。"
        runtime._manual_motion_active = True
        job = getattr(runtime, "_product_io", None)
        if job is not None:
            job.cancel()
        if panel:
            panel.cancel_single_request()
            panel.pending = None
            panel.state.pedal_pending = False
    return ""


def end_manual_motion(runtime):
    panel = getattr(runtime, "_axis_panel", None)
    with (panel.lock if panel else nullcontext()), runtime._trigger_lock:
        if panel:
            panel.cancel_single_request()
            panel.pending = None
            panel.state.pedal_pending = False
        runtime._manual_motion_active = False


def check_safety_inputs(runtime, *, manual_reset=False):
    io = getattr(runtime, "_io_controller", None)
    if io is None or not io.is_open:
        if manual_reset:
            raise RuntimeError("报警复位前无法核对安全输入，请检查 I/O 板连接")
        raise RuntimeError("实体轴自动运行需要已连接的 I/O 板，不能使用模拟安全输入")
    if manual_reset and getattr(runtime, "io_profile", None) != "axis":
        raise RuntimeError("报警复位需要双轴安全输入")
    if getattr(runtime, "io_profile", None) == "axis":
        from services.machine_io import inputs, safety_ready
        values = inputs(io)
        panel = runtime._axis_panel
        if not values.get("curtain_clear", True) or not values.get("safety_ok"):
            reason = "光栅未就绪" if not values.get("curtain_clear", True) else "安全反馈未就绪"
            cycle = getattr(runtime, "_panel_cycle", None)
            if cycle is not None:
                cycle.safety_input_loss = reason
            raise RuntimeError(f"{reason}，安全信号中断")
        if (panel is None or not (panel.active or getattr(runtime, "_manual_motion_active", False))
                or not panel.state.safety or not safety_ready(values)):
            raise RuntimeError("安全信号未就绪，请检查光栅和设备状态")
        if panel.active and not panel.running and (values.get("machine_off", True) or panel.state.stop):
            raise InterruptedError("收到停止请求，已中止双轴启动")
        if manual_reset:
            if (panel.closed.is_set() or panel.active or panel.running or panel.inspecting
                    or not runtime._manual_motion_active or runtime._busy or panel.pending is not None):
                raise RuntimeError("请先停止自动运行，在运行页或手动调试中确认清除报警")
            if panel.state.stop or values.get("machine_off", True):
                raise InterruptedError("停止信号有效，取消报警复位")
            if any(values.get(name) for name in ("machine_on", "foot_switch", "reset_button")):
                raise RuntimeError("请松开启动、脚踏和复位按钮，再确认报警")
            return panel, panel.reset_epoch
        if getattr(getattr(runtime, "_panel_cycle", None), "returning", False) and (
                panel.draining or panel.state.stop or values.get("machine_off", True)):
            raise InterruptedError("收到停止请求，中止返回上下料避让点")
        if getattr(panel, "single_cycle", False) and panel.active and not panel.running:
            panel.check_single_start(values)
        return
    # DI6 is the light curtain. DI5 is a momentary reset button.
    word = io.board.read_di_word()
    if not word & (1 << 6):
        raise RuntimeError("DI6 SAFETY OK 未就绪，请检查安全光栅")


def _new_cycle(runtime, store, mode, roles):
    signal = getattr(runtime, "motionProgress", None)
    if getattr(runtime, "_axis_stop_requested", None) is None:
        runtime._axis_stop_requested = threading.Event()
    return AutomaticMotionCycle(
        motion_for_runtime(runtime), store, roles, mode=mode,
        safety_check=lambda: check_safety_inputs(runtime),
        stop_requested=runtime._axis_stop_requested, log=runtime.logAppended.emit,
        progress=signal.emit if signal is not None else None,
    )


def try_motion_trigger(runtime, roles, *, workflow=None, sequence=None):
    """Return (handled, outcome); disabled preserves the original dispatch."""
    store = settings_for_runtime(runtime)
    mode = store.automatic_mode()
    profile = getattr(runtime, "io_profile", None)
    if workflow and workflow.motion_mode != mode:
        raise RuntimeError("产品定位模式已变化，请重新确认检测流程")
    if profile == "axis" and getattr(runtime._panel_cycle, "workflow", None) != workflow:
        raise RuntimeError("检测流程已更改，请重新启动双轴面板")
    if profile == "axis" and (mode != "servo" or runtime._panel_cycle is None):
        raise RuntimeError("仅允许通过双轴面板启动实体检测")
    if mode == "servo" and profile in ("legacy", "invalid"):
        raise RuntimeError("实体双轴定位需要双轴接线配置，请核对 config/machine_io.json 并重启")
    if mode == "disabled":
        motion = getattr(runtime, "_axis_motion", None)
        if motion is not None and motion.drives:
            raise RuntimeError("仍有待处理的轴状态，请先进入双轴手动调试处理")
        return False, None
    try:
        return _run_positioned_inspection(runtime, store, mode, roles, workflow=workflow, sequence=sequence)
    except Exception as exc:
        if hasattr(runtime, "motionProgress"):
            runtime.motionProgress.emit(MotionProgress(str(store.points_path.parent), mode, "error", detail=str(exc)))
        raise


def _run_positioned_inspection(runtime, store, mode, roles, *, workflow=None, sequence=None):
    plan = runtime_capture_plan(runtime, configured_roles=roles)
    channels = [channel.to_mapping() for channel in plan.channels_for_roles(roles)]
    if workflow:
        channels = workflow.order_channels(channels, roles)
    if not channels or {c["role"] for c in channels} != set(roles):
        raise ValueError("轴定位通道与当前产品检测通道不一致")
    if not plan.uses_channel_mapping:
        # Independent cameras retain their saved exposure, gain and light mode.
        for channel in channels:
            channel["preserve_camera_settings"] = True
    cycle = getattr(runtime, "_panel_cycle", None)
    if cycle is None:
        cycle = _new_cycle(runtime, store, mode, [c["role"] for c in channels])
    elif cycle.product != str(store.points_path.parent) or list(cycle.points) != [c["role"] for c in channels]:
        raise RuntimeError("产品或通道发生变化，请重新启动")
    from .execution import _run_single_multi_light_trigger
    outcome = _run_single_multi_light_trigger(runtime, roles, motion_cycle=cycle, channels_override=channels,
                                              workflow=workflow, sequence=sequence)
    if outcome is not None:
        if outcome.error_message or outcome.final_result == "PRECHECK_FAILED":
            cycle.report("error", detail=outcome.error_message)
        elif getattr(runtime, "_panel_cycle", None) is None:
            cycle.report("complete")
    return True, outcome


def request_motion_stop(runtime):
    event = getattr(runtime, "_axis_stop_requested", None)
    if event is not None:
        event.set()
    motion = getattr(runtime, "_axis_motion", None)
    if motion is not None:
        motion.cancel.set()

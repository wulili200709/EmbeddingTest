"""Opt-in product positioning. Legacy products never instantiate a drive."""
from pathlib import Path
import threading

from common.app_paths import writable_embedding_test_root
from services.manual_motion import ManualMotion, MotionSettingsStore
from services.automatic_motion import AutomaticMotionCycle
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


def check_safety_inputs(runtime):
    io = getattr(runtime, "_io_controller", None)
    if io is None or not io.is_open:
        raise RuntimeError("实体轴自动运行需要已连接的 I/O 板，不能使用模拟安全输入")
    # Diagram labels DI5 / DI6 are zero-based board channel numbers.
    word = io.board.read_di_word()
    if not word & (1 << 5):
        raise RuntimeError("DI5 RESET OK 未就绪，请在现场执行人工复位")
    if not word & (1 << 6):
        raise RuntimeError("DI6 SAFETY OK 未就绪，请检查安全光栅")


def try_motion_trigger(runtime, roles):
    """Return (handled, outcome); disabled preserves the original dispatch."""
    store = settings_for_runtime(runtime)
    mode = store.automatic_mode()
    if mode == "disabled":
        motion = getattr(runtime, "_axis_motion", None)
        if motion is not None and motion.drives:
            raise RuntimeError("仍有待处理的轴状态，请先进入双轴手动调试处理")
        return False, None
    plan = runtime_capture_plan(runtime, configured_roles=roles)
    channels = [channel.to_mapping() for channel in plan.channels_for_roles(roles)]
    if not channels or {c["role"] for c in channels} != set(roles):
        raise ValueError("轴定位通道与当前产品检测通道不一致")
    if not plan.uses_channel_mapping:
        # Independent cameras retain their saved exposure, gain and light mode.
        for channel in channels:
            channel["preserve_camera_settings"] = True
    stop_requested = getattr(runtime, "_axis_stop_requested", None)
    if stop_requested is None:
        stop_requested = runtime._axis_stop_requested = threading.Event()
    cycle = AutomaticMotionCycle(
        motion_for_runtime(runtime), store, [c["role"] for c in channels], mode=mode,
        safety_check=lambda: check_safety_inputs(runtime),
        stop_requested=stop_requested, log=runtime.logAppended.emit,
    )
    from .execution import _run_single_multi_light_trigger
    return True, _run_single_multi_light_trigger(runtime, roles, motion_cycle=cycle, channels_override=channels)


def request_motion_stop(runtime):
    event = getattr(runtime, "_axis_stop_requested", None)
    if event is not None:
        event.set()
    motion = getattr(runtime, "_axis_motion", None)
    if motion is not None:
        motion.cancel.set()

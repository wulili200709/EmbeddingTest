"""External-edge dispatch for a product that only controls mapped I/O."""
import time
from datetime import datetime
from pathlib import Path

from devices.di_poller import DiPoller
from services.inspection_workflow import active_source, parse
from services.io_test import run_test
from services.machine_io import SingleCycleTrigger, inputs, safety_ready


def selected(runtime):
    directory = getattr(getattr(runtime, "_session", None), "product_dir", None)
    if not isinstance(directory, (str, Path)) or not directory:
        return None
    source = active_source(Path(directory))
    if source is not None:
        workflow = parse(source)
        if workflow.io_only:
            return Path(directory), source, workflow
    return None


def disarm(runtime):
    job = getattr(runtime, "_product_io", None)
    if job is None:
        return
    runtime._product_io = None
    job.cancel()
    if job.monitor:
        job.monitor.stop()
    runtime.wait_for_trigger_task()
    job.report("stopped", "监听已停止")


def arm(runtime, selection):
    if runtime._busy or runtime._manual_motion_active:
        raise RuntimeError("设备正在运行或调试，请结束后重新进入运行界面")
    if getattr(runtime._permission_manager, "is_locked", False):
        raise RuntimeError("请先处理 NG 锁定")
    disarm(runtime)
    runtime._stop_di_poller()
    if not runtime.initialize_startup_io():
        raise RuntimeError(f"I/O 板未连接，{runtime._io_status_detail}")
    job = ProductRun(runtime, *selection)
    runtime._product_io = job
    try:
        job.start()
    except Exception:
        disarm(runtime)
        raise
    return job


class ProductRun:
    def __init__(self, runtime, directory, source, workflow):
        self.rt = runtime
        self.directory, self.source, self.workflow = directory, source, workflow
        self.io = runtime._io_controller
        self.profile = runtime.io_profile
        self.trigger, self.plan = workflow.bind(self.io.mapping, self.profile)
        self.monitor = None
        self.pedal = SingleCycleTrigger()
        self.pending = None
        self.completed = 0
        self.failed = False

    def start(self):
        if self.profile == "axis":
            panel = self.rt._axis_panel
            if not panel or panel.io is not self.io or panel.closed.is_set():
                raise RuntimeError("双轴安全面板未连接")
            panel.release_probe()
        else:
            self.monitor = DiPoller(self.io, input_names=[self.trigger.name])
            self.monitor.add_change_callback(self.on_edge)
            self.monitor.start()

    def cancel(self):
        self.pending = None
        self.pedal.reset()
        self.rt._axis_stop_requested.set()

    def eligible(self):
        rt = self.rt
        return (rt._product_io is self and rt._axis_runtime_workspace and not rt._manual_motion_active
                and not rt._busy and self.pending is None and not self.failed
                and not getattr(rt._permission_manager, "is_locked", False))

    def on_edge(self, event):
        edge = "rising" if self.workflow.edge == "上升沿" else "falling"
        if event.name == self.trigger.name and event.edge == edge and self.eligible():
            self.queue()

    def sample_panel(self, panel, values, now):
        # Use the cabinet's existing DI sample and require a fresh release after a stop.
        allowed = (panel.state.safety and not panel.state.stop and not values.get("reset_button")
                   and not panel.active and not panel._test_lamps)
        if not allowed:
            self.cancel()
            return
        if self.pedal.sample(values, now, eligible=self.eligible()) == "foot_switch":
            self.queue()

    def queue(self):
        token = (time.monotonic(), object())
        self.pending = token
        self.rt._workflowEdge.emit(self, token)

    def accept(self, token):
        if token is not self.pending:
            return
        self.pending = None
        if not self.eligible() or time.monotonic() - token[0] > 1:
            return
        self.rt._submit_trigger_task(self.execute, description="纯 I/O")

    def check(self):
        rt = self.rt
        if (rt._product_io is not self or not rt._axis_runtime_workspace or rt._manual_motion_active
                or rt._axis_stop_requested.is_set()):
            raise InterruptedError("纯 I/O 流程已停止")
        if rt._io_controller is not self.io or not self.io.is_open or rt.io_profile != self.profile:
            raise RuntimeError("I/O 连接已变化")
        if Path(rt._session.product_dir) != self.directory or getattr(rt._permission_manager, "is_locked", False):
            raise RuntimeError("产品已切换或存在 NG 锁定")
        if getattr(getattr(rt, "_axis_motion", None), "drives", None):
            raise RuntimeError("轴操作占用设备")
        if self.profile == "axis":
            panel = rt._axis_panel
            levels = inputs(self.io)
            if (not panel or panel.io is not self.io or panel.closed.is_set() or panel.active
                    or panel.running or panel.inspecting or not panel.state.safety or panel.state.stop
                    or not safety_ready(levels) or levels.get("machine_off", True) or levels.get("reset_button")):
                raise RuntimeError("双轴安全输入未就绪或收到停止请求")

    def report(self, kind, message):
        stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self.rt.logAppended.emit(f"[纯 I/O] {message}")
        self.rt.productIOChanged.emit(self, kind, message, stamp)

    def execute(self):
        try:
            self.check()
            if (active_source(self.directory) != self.source
                    or self.workflow.bind(self.io.mapping, self.profile) != (self.trigger, self.plan)):
                raise RuntimeError("流程或点位已变化，请重新进入运行界面")
            self.report("running", f"{self.trigger.name} 触发，执行 {self.plan.name}")
            run_test(self.plan, self.io, self.rt._axis_stop_requested,
                     lambda text: self.report("step", text),
                     lambda name, on: self.report("output", name + (" 开启" if on else " 关闭")),
                     guard=self.check)
            self.completed += 1
            self.report("ready", f"已完成 {self.completed} 轮，等待下次触发")
        except Exception as exc:
            self.failed = True
            self.report("error", f"本轮中止，{exc}。请核对后重新监听")

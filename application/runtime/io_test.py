"""Keep a diagnostic run on the confirmed board and outside inspection dispatch."""
import threading
from contextlib import nullcontext

from services.io_test import compile_test, run_test
from services.machine_io import inputs, safety_ready


class TestConnection:
    def __init__(self, runtime, io):
        self.runtime = runtime
        self.io = io
        self.cancel = threading.Event()
        self._running = threading.Lock()

    def check(self):
        rt = self.runtime
        if self.io is None or rt._io_controller is not self.io or not self.io.is_open:
            raise RuntimeError("I/O 板未连接或连接已变化，请重新打开 I/O 测试")
        if (not rt._manual_motion_active or rt._busy
                or getattr(getattr(rt, "_axis_motion", None), "drives", None)):
            raise RuntimeError("检测或轴操作占用设备，不能执行测试")
        if getattr(getattr(rt, "_permission_manager", None), "is_locked", False):
            raise RuntimeError("请先处理 NG 锁定")
        if rt.io_profile == "axis":
            panel = rt._axis_panel
            if (not panel or panel.io is not self.io or panel.closed.is_set()
                    or panel.active or panel.running or panel.inspecting):
                raise RuntimeError("双轴面板未就绪或正在运行")
            levels = inputs(self.io)
            if (not panel.state.safety or panel.state.stop or not safety_ready(levels)
                    or levels.get("machine_off", True)):
                raise RuntimeError("双轴停止信号有效或安全输入未就绪")
        elif rt.io_profile != "legacy":
            raise RuntimeError("设备接线类型无效")

    def execute(self, source, plan, log, changed):
        with self._running:
            if self.cancel.is_set():
                raise InterruptedError("测试已停止")
            self.check()
            if compile_test(source, self.io.mapping) != plan:
                raise RuntimeError("点位映射已变化，请重新核对")
            tower = getattr(self.runtime, "_tower_light_controller", None)
            # A station without a camera runner only has a UI indicator, with no board timers.
            reserve = getattr(tower, "lamp_test", None) if plan.tests_tower else None
            with reserve(self.io) if reserve else nullcontext():
                run_test(plan, self.io, self.cancel, log, changed, guard=self.check)

    def stop_and_wait(self):
        self.cancel.set()
        # Keep the board open until the worker has finished switching its lights off.
        with self._running:
            pass

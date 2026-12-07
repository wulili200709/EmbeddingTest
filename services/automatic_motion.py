"""One product's absolute-position cycle; no homing and no motion retries."""
from __future__ import annotations

import threading
import time

from devices.m56_servo import STO_ALARM
from services.manual_motion import AxisSettings


class AutomaticMotionCycle:
    def __init__(self, motion, store, roles, *, mode, safety_check, stop_requested, log):
        self.motion = motion
        self.simulated = mode == "simulation"
        self.safety_check = safety_check
        self.stop_requested = stop_requested
        self.log = log
        self.monitor_stop = threading.Event()
        self.monitor = None
        self.safety_error = ""
        self.targets = None
        self.started = False
        data = store.read_strict(store.points_path)
        points = data.get("simulation" if self.simulated else "absolute", {})
        machine = store.read_strict(store.machine_path)
        defaults = [{"lower": -10000, "upper": 10000}] * 2 if self.simulated else []
        rows = machine.get("simulation_axes" if self.simulated else "axes", defaults)
        if not isinstance(rows, list) or len(rows) != 2:
            raise ValueError("请先保存两根轴的设备参数")
        self.axes = [AxisSettings(**row) for row in rows]
        self.points = {}
        if not roles or len(set(roles)) != len(roles):
            raise ValueError("自动轴定位需要有效且不重复的检测通道")
        for role in roles:
            pair = points.get(role)
            if not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int for n in pair):
                raise ValueError(f"{role} 缺少有效的双轴绝对位置示教点")
            for axis, position in zip(self.axes, pair):
                axis.check_position(position)
            self.points[role] = tuple(pair)

    def check(self):
        if self.safety_error:
            raise RuntimeError(self.safety_error)
        if self.stop_requested.is_set() or self.motion.cancel.is_set():
            raise InterruptedError("双轴自动检测已中止")
        if not self.simulated:
            self.safety_check()

    def _watch_safety(self):
        # Latch a sampled dropout even if the relay recovers during inference.
        # Hardware safety relays/STO remain responsible for emergency stopping.
        while not self.monitor_stop.wait(0.05):
            try:
                if self.stop_requested.is_set():
                    raise InterruptedError("双轴自动检测已中止")
                self.safety_check()
            except Exception as exc:
                self.safety_error = str(exc)
                self.motion.cancel.set()
                self.log(f"[motion] 安全监控中止本轮：{exc}")
                return

    def start(self):
        if self.motion.drives or self.motion.fault:
            raise RuntimeError("轴状态待确认，请先进入双轴手动调试处理并重新连接核对")
        self.motion.cancel.clear()
        self.check()
        self.started = True
        if not self.simulated:
            self.monitor = threading.Thread(target=self._watch_safety, name="axis-safety", daemon=True)
            self.monitor.start()
        self.log("[motion] " + ("模拟轴定位" if self.simulated else "实体轴定位") + "：连接双轴")
        self.motion.connect(self.axes, self.simulated)
        self.motion.guard = self.check
        samples = self.motion.snapshots()
        # Check both current positions and drive states before enabling either axis.
        for index, sample in enumerate(samples):
            self.axes[index].check_position(sample.ip)
            if not sample.idle or sample.al not in (0, STO_ALARM):
                raise RuntimeError(f"轴{index + 1}未静止或有非 STO 报警，AL={sample.al:08X}")
        for index, sample in enumerate(samples):
            self.check()
            if sample.al == STO_ALARM:
                self.motion.reset_sto(index)
        samples = self.motion.snapshots()
        if any(s.al or s.sc & 4 or not s.sc & 32768 or not s.idle for s in samples):
            raise RuntimeError("双轴尚未同时达到无报警、静止和 Servo Ready 状态")
        for index in range(2):
            self.check()
            self.motion.enable(index)
        for index in range(2):
            self.check()
            self.motion.brake(index, True)
        while time.monotonic() < max(self.motion.release_at):
            self.check()
            time.sleep(0.02)
        self.check()

    def move_to(self, role):
        self.check()
        self.targets = self.points[role]
        self.log(f"[motion] {role} 移动到绝对位置 {self.targets}")
        self.motion.move(dict(enumerate(self.targets)))
        self.check_stationary()
        self.log(f"[motion] {role} 双轴到位，开始采集")

    def check_stationary(self):
        self.check()
        samples = self.motion.snapshots()
        if self.targets is None or not all(s.at(p) for s, p in zip(samples, self.targets)):
            raise RuntimeError("拍照点轴位置或就绪状态发生变化，本轮中止")

    def finish(self):
        if not self.started:
            return
        try:
            had_connection = bool(self.motion.drives)
            self.motion.safe_close()
            if had_connection:
                self.log("[motion] 双轴已停止、下发抱闸并断开连接")
        finally:
            self.motion.guard = None
            self.monitor_stop.set()
            if self.monitor is not None:
                self.monitor.join()
            self.started = False


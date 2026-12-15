"""One product's absolute-position cycle; no homing and no motion retries."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from devices.m56_servo import STO_ALARM
from services.manual_motion import AxisSettings, axis_feedback, axis_problem, monitor_feedback, validate_enable_sample


PARK_ROLE = "park"


@dataclass(frozen=True)
class MotionProgress:
    product: str
    mode: str
    stage: str
    role: str = ""
    positions: tuple[int, int] | None = None
    targets: tuple[int, int] | None = None
    order: tuple[str, ...] = ()
    detail: str = ""


class _StartupTrace:
    """Keep only existing readbacks. Format once outside the enable sequence."""

    def __init__(self):
        self.started_at = datetime.now().isoformat(timespec="milliseconds")
        self.origin = time.monotonic()
        self.readings = []
        self.enables = []

    def record(self, stage, samples, first_index=0):
        self.readings.append((stage, samples, first_index))

    def record_enable(self, index, sent_at, elapsed, reads, confirmed, last):
        self.enables.append((index, sent_at, datetime.now(), elapsed, reads, confirmed))
        if reads > 1:
            self.record(f"轴{index + 1}使能末次反馈", last)

    def write(self, log, product, mode, result):
        try:
            parts = [f"[axis-start] {self.started_at} 产品={Path(product).name} 模式={mode} {result}"]
            for stage, samples, first_index in self.readings:
                # Drives are sampled sequentially. Use each sample's own timestamp.
                feedback = " / ".join(
                    f"+{(s.stamp - self.origin) * 1000:.1f}ms {axis_feedback(i, s)} 位置={s.ip}"
                    for i, s in enumerate(samples, first_index)
                )
                parts.append(f"{stage} {feedback}")
            for index, sent, ended, elapsed, reads, confirmed in self.enables:
                outcome = "确认" if confirmed else "中止"
                parts.append(f"轴{index + 1}使能指令 发出={sent.isoformat(timespec='milliseconds')} "
                             f"{outcome}={ended.isoformat(timespec='milliseconds')} "
                             f"耗时={elapsed * 1000:.1f}ms 读回次数={reads}")
            log(" | ".join(parts))
        except Exception:
            # A diagnostic sink must never mask the drive error or change recovery.
            pass


class AutomaticMotionCycle:
    def __init__(self, motion, store, roles, *, mode, safety_check, stop_requested, log, progress=None):
        self.motion = motion
        self.progress = progress
        self.product = str(store.points_path.parent)
        self.mode = mode
        self.role = ""
        self.positions = None
        self.simulated = mode == "simulation"
        self.safety_check = safety_check
        self.stop_requested = stop_requested
        self.log = log
        self.monitor_stop = threading.Event()
        self.monitor = None
        self.safety_error = ""
        self.targets = None
        self.returning = False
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
        park, enabled = store.park_point(self.simulated, data=data)
        self.park_target = park if enabled else None
        if self.park_target is not None:
            for axis, position in zip(self.axes, self.park_target):
                axis.check_position(position)

    def report(self, stage, samples=None, *, detail=""):
        if samples is not None:
            self.positions = (samples[0].ip, samples[1].ip)
        if self.progress is not None:
            self.progress(MotionProgress(
                self.product, self.mode, stage, self.role, self.positions,
                self.targets, tuple(self.points), detail,
            ))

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
        trace = _StartupTrace()
        try:
            self._start(trace)
        except Exception as exc:
            trace.write(self.log, self.product, self.mode, f"启动中止={exc}")
            raise
        trace.write(self.log, self.product, self.mode, "启动准备完成")

    def _start(self, trace):
        self.report("connecting")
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
        trace.record("启动初检", samples)
        self.report("preparing", samples)
        # Check both current positions and drive states before enabling either axis.
        for index, sample in enumerate(samples):
            self.axes[index].check_position(sample.ip)
            if sample.al not in (0, STO_ALARM):
                raise RuntimeError(axis_problem(index, sample, stage="启动初检时已存在，未发送使能指令。请停机排查后点击「清除报警」"))
            if not sample.idle:
                raise RuntimeError(f"轴{index + 1}未静止，{axis_feedback(index, sample)}")
            if sample.al == STO_ALARM and sample.sc & 1:
                raise RuntimeError(f"轴{index + 1}仍使能，不能清除 STO 报警")
        for index, sample in enumerate(samples):
            self.check()
            if sample.al == STO_ALARM:
                self.log(f"[motion] 轴{index + 1} 检测到单独 STO 报警，尝试清除")
                readback = self.motion.reset_sto(index)
                trace.record(f"轴{index + 1}清警后", (readback,), index)
        samples = self.motion.snapshots()
        trace.record("使能前复核", samples)
        for index, sample in enumerate(samples):
            validate_enable_sample(index, sample)
        for index in range(2):
            self.check()
            self.report(f"enabling_{index + 1}", samples)
            samples = self.motion.enable(index, trace=trace, require_pair=True)
        self.report("enabled", samples)
        for index in range(2):
            self.check()
            self.motion.brake(index, True, require_pair=True)
        while time.monotonic() < max(self.motion.release_at):
            self.check()
            time.sleep(0.02)
        self.check()
        samples = self.motion.snapshots()
        for index, sample in enumerate(samples):
            validate_enable_sample(index, sample, must_stay_enabled=True)
            self.axes[index].check_position(sample.ip)
            if not self.motion.released[index]:
                raise RuntimeError(f"轴{index + 1}松闸状态未确认")
        self.check()
        self.report("axes_ready", samples)

    def move_to(self, role):
        self._position(role, self.points[role])

    def return_to_park(self):
        if self.park_target is None:
            return
        self.returning = True
        try:
            self.check_stationary()
            self._position(PARK_ROLE, self.park_target)
        finally:
            self.returning = False

    def _position(self, role, target):
        self.check()
        self.role = role
        self.targets = target
        stage = "parking" if role == PARK_ROLE else "moving"
        label = "上下料避让点" if role == PARK_ROLE else role
        self.report(stage)
        self.log(f"[motion] {label} 移动到绝对位置 {self.targets}")
        self.motion.move(dict(enumerate(self.targets)), on_sample=lambda samples: self.report(stage, samples))
        self.check_stationary()
        self.report("parked" if role == PARK_ROLE else "arrived")
        self.log(f"[motion] {label} 双轴到位")

    def check_stationary(self):
        self.check()
        samples = self.motion.snapshots()
        if self.targets is None or not all(s.at(p) for s, p in zip(samples, self.targets)):
            label = "上下料避让点" if self.role == PARK_ROLE else "拍照点"
            for index, sample in enumerate(samples):
                if sample.al or sample.sc & 4:
                    raise RuntimeError(axis_problem(index, sample, stage=f"{label}复核时检测到"))
            raise RuntimeError(f"{label}轴位置或就绪状态发生变化，本轮中止")
        self.positions = (samples[0].ip, samples[1].ip)

    def finish(self):
        if not self.started:
            return
        self.report("stopping")
        try:
            final_samples = self.motion.safe_close()
            if final_samples:
                try:
                    self.log("[双轴] 停止并下发抱闸后，断开通信前采样 " + monitor_feedback(final_samples))
                except Exception:
                    # Losing a log entry must not change a successful shutdown into a motion fault.
                    pass
        finally:
            self.motion.guard = None
            self.monitor_stop.set()
            if self.monitor is not None:
                self.monitor.join()
            self.started = False


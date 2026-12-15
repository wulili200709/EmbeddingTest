"""Manual absolute-position motion. All drive calls belong to one worker thread."""
from __future__ import annotations

import time
import threading
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

from common.safe_io import atomic_write_json
from devices.m56_servo import (
    ALARM_RESET, ALARM_WITH_DETAIL, STO_ALARM, NoAlarmToClear, RealDrive, SimDrive,
    alarm_hint, alarm_text, clear_sto_alarm, validate_alarm_codes,
)

# Software acceptance deadline, independent of positioning and brake delays.
# An in-flight TCP call may finish later. Never accept that late response.
ENABLE_TIMEOUT_S = 0.500
ENABLE_POLL_S = 0.020


@dataclass(frozen=True)
class AxisSettings:
    host: str = ""
    lower: int = 0
    upper: int = 0
    step: int = 100
    velocity: int = 24
    acceleration: int = 60
    deceleration: int = 60
    timeout: float = 30
    brake_wait_ms: int = 200
    closed_releases: bool = True

    def validate(self):
        if not -2147483647 <= self.lower < self.upper <= 2147483647:
            raise ValueError("请设置有效的正负软限位，并预留机械余量")
        if not 1 <= self.step <= 2147483647:
            raise ValueError("点动步长必须大于零")
        if not 1 <= self.velocity <= 24000:
            raise ValueError("速度原始值需在 1～24000 内")
        if not all(1 <= value <= 30000 for value in (self.acceleration, self.deceleration)):
            raise ValueError("加减速原始值需在 1～30000 内")
        if not 0 < self.timeout <= 300 or not 0 <= self.brake_wait_ms <= 10000:
            raise ValueError("到位超时或抱闸等待参数无效")

    def check_position(self, target):
        self.validate()
        if not self.lower <= target <= self.upper:
            raise ValueError(f"位置 {target} 超出软限位 [{self.lower}, {self.upper}]")


class MotionSettingsStore:
    def __init__(self, machine_path, product_dir):
        self.machine_path = Path(machine_path)
        self.points_path = Path(product_dir) / "motion_points.json"

    @staticmethod
    def read_strict(path):
        path = Path(path)
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"轴配置格式错误：{path.name}")
        return data

    def automatic_mode(self):
        # A damaged file must never silently disable positioning.
        mode = self.read_strict(self.points_path).get("automatic_mode", "disabled")
        if mode not in ("disabled", "simulation", "servo"):
            raise ValueError("产品轴定位模式无效，请重新配置")
        return mode

    def save_automatic_mode(self, mode):
        if mode not in ("disabled", "simulation", "servo"):
            raise ValueError("产品轴定位模式无效")
        data = self.read_strict(self.points_path)
        data["schema_version"] = 1
        data["automatic_mode"] = mode
        atomic_write_json(self.points_path, data)

    def axes(self, simulated=False):
        data = self.read_strict(self.machine_path)
        defaults = [{"lower": -10000, "upper": 10000}] * 2 if simulated else [{}, {}]
        rows = data.get("simulation_axes" if simulated else "axes", defaults)
        if len(rows) != 2:
            raise ValueError("轴参数必须包含两根轴")
        return [AxisSettings(**row) for row in rows]

    def save_axes(self, axes, simulated=False):
        for axis in axes:
            axis.validate()
        data = self.read_strict(self.machine_path)
        data["schema_version"] = 1
        data["simulation_axes" if simulated else "axes"] = [asdict(a) for a in axes]
        atomic_write_json(self.machine_path, data)

    def points(self, simulated):
        data = self.read_strict(self.points_path)
        return data.get("simulation" if simulated else "absolute", {})

    def save_point(self, role, positions, simulated):
        from common.camera_roles import CAMERA_ROLES
        if role not in CAMERA_ROLES or len(positions) != 2:
            raise ValueError("无效的通道或双轴位置")
        data = self.read_strict(self.points_path)
        data["schema_version"] = 1
        data.setdefault("simulation" if simulated else "absolute", {})[role] = list(positions)
        atomic_write_json(self.points_path, data)

    @staticmethod
    def _park_key(simulated):
        return "simulation_park" if simulated else "park"

    def park_point(self, simulated, *, data=None):
        if data is None:
            data = self.read_strict(self.points_path)
        key = self._park_key(simulated)
        if key not in data:
            return None, False
        entry = data[key]
        if not isinstance(entry, dict) or type(entry.get("enabled")) is not bool:
            raise ValueError("上下料避让点配置无效，请重新示教")
        pair = entry.get("positions")
        if not isinstance(pair, list) or len(pair) != 2 or any(type(p) is not int for p in pair):
            raise ValueError("上下料避让点位置无效，请重新示教")
        return tuple(pair), entry["enabled"]

    def save_park_point(self, positions, simulated):
        data = self.read_strict(self.points_path)
        # Re-teaching never silently activates a different destination.
        data[self._park_key(simulated)] = {"positions": list(positions), "enabled": False}
        self.park_point(simulated, data=data)
        atomic_write_json(self.points_path, data)

    def enable_park(self, enabled, simulated):
        data = self.read_strict(self.points_path)
        pair, _ = self.park_point(simulated, data=data)
        if pair is None:
            raise ValueError("请先示教上下料避让点")
        if enabled:
            for axis, position in zip(self.axes(simulated), pair):
                axis.check_position(position)
        data[self._park_key(simulated)]["enabled"] = bool(enabled)
        atomic_write_json(self.points_path, data)


@dataclass(frozen=True)
class AlarmReview:
    indices: tuple[int, ...]
    drives: tuple
    alarms: tuple[int, int]
    details: tuple[int | None, int | None]
    positions: tuple[int, int]
    states: tuple[int, int]
    safety: object

    @property
    def axes(self):
        return "、".join(f"轴{i+1}" for i in self.indices)

    @property
    def description(self):
        lines = []
        for i in self.indices:
            al, detail = self.alarms[i], self.details[i]
            aux = "" if detail is None else f" · 辅码 {detail:08X}"
            lines.append(f"轴{i+1} · {alarm_text(al, detail)} · AL {al:08X}{aux}")
        return "\n".join(lines)

    def matches(self, samples):
        return (tuple(s.ip for s in samples) == self.positions
                and tuple(s.al for s in samples) == self.alarms
                and tuple(s.sc for s in samples) == self.states
                and all(samples[i].alarm_aux is None or samples[i].alarm_aux == self.details[i]
                        for i in self.indices))


def axis_feedback(index, sample):
    """Format an existing drive sample, without querying the drive again."""
    alarm = f" {sample.alarm_reason}" if sample.alarm_reason else ""
    return (f"轴{index + 1} {sample.codes} "
            f"使能={int(bool(sample.sc & 1))} ServoReady={int(bool(sample.sc & 32768))} "
            f"故障位={int(bool(sample.sc & 4))} 静止={int(sample.idle)}{alarm}")


def axis_problem(index, sample, *, stage=""):
    reason = "存在 STO 报警" if sample.al == STO_ALARM else sample.alarm_reason
    prefix = f"轴{index + 1} {reason or '伺服状态异常'}"
    if stage:
        prefix += f"，{stage}"
    return (f"{prefix}，{sample.state_text}。{alarm_hint(sample.al, sample.alarm_aux)}"
            f"（轴{index + 1} {sample.codes}）")


def monitor_feedback(samples):
    """Summarize a state change using existing readings. Output is not brake feedback."""
    return " / ".join(
        f"轴{i} {s.alarm_reason or '无报警'} · {s.state_text}（{s.codes} "
        f"位置={s.ip} 编码器={s.ep} 输出={s.output:04X}）"
        for i, s in enumerate(samples, 1)
    )


def validate_enable_sample(index, sample, *, must_stay_enabled=False, stage=""):
    """Only a missing, not-yet-confirmed enable bit may be pending."""
    if sample.al or sample.sc & 4:
        raise ValueError(axis_problem(index, sample, stage=stage))
    elif not sample.stopped_for_reset:
        reason = "未保持静止"
    elif not sample.sc & 32768:
        reason = "伺服未就绪"
    elif must_stay_enabled and not sample.ready:
        reason = "使能反馈丢失"
    else:
        return
    raise ValueError(f"轴{index + 1} {reason}，{axis_feedback(index, sample)}")


class ManualMotion:
    def __init__(self, drive_factory=None):
        self.drive_factory = drive_factory
        self.drives = []
        self.axes = []
        self.released = [False, False]
        self.held = [False, False]
        self.release_at = [0.0, 0.0]
        self.cancel = threading.Event()
        self.fault = ""
        self.guard = None
        self._review = None
        self._display_aux = {}
        self.simulated = True

    def connect(self, axes, simulated):
        if self.drives:
            raise ValueError("请先停止、抱闸并断开现有连接")
        for axis in axes:
            axis.validate()
            if not simulated and not axis.host.strip():
                raise ValueError("请填写两根轴的 IP")
        if not simulated and axes[0].host.strip() == axes[1].host.strip():
            raise ValueError("两根轴需要不同的 IP")
        self.axes = list(axes)
        self._display_aux.clear()
        self.simulated = simulated
        self.released = [False, False]
        self.held = [False, False]
        self.cancel.clear()
        self.fault = ""
        try:
            factory = self.drive_factory or (SimDrive if simulated else RealDrive)
            for axis in axes:
                drive = factory(axis.host)
                self.drives.append(drive)
                drive.verify()
            return self.snapshots()
        except Exception:
            for drive in self.drives:
                drive.close()
            self.drives = []
            raise

    def snapshots(self):
        if len(self.drives) != 2:
            raise ValueError("请先连接两根轴")
        try:
            samples = [drive.snapshot() for drive in self.drives]
            for i, sample in enumerate(samples):
                if not sample.ready:
                    self.released[i] = False
            return samples
        except Exception:
            self.released = [False, False]
            self.held = [False, False]
            raise

    def display_snapshots(self, *, refresh=None, samples=None):
        """Idle diagnostics only. Never delay the timing-critical control loop for auxiliary codes."""
        samples = self.snapshots() if samples is None else list(samples)
        stopped = all(s.stopped_for_reset for s in samples)
        for index, sample in enumerate(samples):
            if not sample.al & ALARM_WITH_DETAIL or not stopped or self.cancel.is_set():
                self._display_aux.pop(index, None)
                continue
            cached = self._display_aux.get(index)
            if refresh == index or cached is None or cached[0] != sample.al:
                try:
                    detail = self.drives[index].alarm_detail()
                except Exception:
                    # Preserve the primary alarm even if this firmware lacks the auxiliary read.
                    detail = None
                self._display_aux[index] = (sample.al, detail)
            samples[index] = replace(sample, alarm_aux=self._display_aux[index][1])
        return samples

    def _enable_guard(self):
        if self.guard:
            self.guard()
        if self.cancel.is_set():
            raise InterruptedError("已取消伺服使能")
        if self.fault:
            raise RuntimeError(f"轴状态待确认，{self.fault}")

    def _validate_enable_pair(self, samples, required, stage):
        for i, sample in enumerate(samples):
            validate_enable_sample(i, sample, must_stay_enabled=i in required, stage=stage)
            self.axes[i].check_position(sample.ip)

    def enable(self, index, *, trace=None, require_pair=False):
        """Write once. Wait only for the requested enable bit, never for a fault to clear."""
        self._enable_guard()
        before = self.snapshots()
        if trace is not None:
            trace.record(f"轴{index + 1}使能前", before)
        # Automatic startup enables axes in order. Do not tolerate loss of an
        # already confirmed axis, including one enabled before this command.
        required = set(range(index)) if require_pair else set()
        self._validate_enable_pair(before, required, "使能前已检测到，未发送使能指令")
        required.update(i for i, s in enumerate(before) if s.ready)
        self._enable_guard()
        reads = 0
        last = None
        confirmed = False
        sent_at = datetime.now()
        started = time.perf_counter()
        deadline = started + ENABLE_TIMEOUT_S
        try:
            self.drives[index].opcode(0x9f)
            while True:
                self._enable_guard()
                if time.perf_counter() >= deadline:
                    break
                last = self.snapshots()
                reads += 1
                if reads == 1 and trace is not None:
                    trace.record(f"轴{index + 1}使能后", last)
                self._enable_guard()
                self._validate_enable_pair(last, required, f"发出轴{index + 1}使能指令后检测到")
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                if last[index].ready:
                    confirmed = True
                    return last
                self.cancel.wait(min(ENABLE_POLL_S, remaining))
            detail = axis_feedback(index, last[index]) if last is not None else "未取得指令后的反馈"
            raise TimeoutError(f"轴{index + 1}使能确认超时，限时 {ENABLE_TIMEOUT_S * 1000:.0f} ms，{detail}")
        finally:
            if trace is not None:
                trace.record_enable(index, sent_at, time.perf_counter() - started, reads, confirmed, last)

    def brake(self, index, release, *, require_pair=False):
        samples = self.snapshots()
        if release and require_pair and not all(s.ready and s.idle for s in samples):
            raise ValueError("双轴未同时使能、静止和就绪，停止松闸")
        sample = samples[index]
        if release and (sample.al or sample.sc & 4):
            raise ValueError(axis_problem(index, sample, stage="未发送松闸指令"))
        if not sample.idle or (release and (self.fault or not sample.ready)):
            raise ValueError("解除抱闸需要使能且静止；抱闸需要轴已停止")
        axis = self.axes[index]
        if release:
            axis.check_position(sample.ip)
            if self.guard:
                self.guard()
        self.released[index] = False
        self.held[index] = False
        self.drives[index].brake(release, axis.closed_releases)
        self.released[index] = release
        self.held[index] = not release
        self.release_at[index] = time.monotonic() + axis.brake_wait_ms / 1000

    def reset_sto(self, index):
        if self.guard:
            self.guard()
        self.released[index] = False
        try:
            return clear_sto_alarm(self.drives[index], guard=self.guard)
        except NoAlarmToClear as exc:
            raise NoAlarmToClear(f"轴{index + 1}：{exc}") from exc

    def _reset_safety(self):
        if self.fault:
            raise RuntimeError("轴状态待确认，请先处理故障并重新连接")
        if self.cancel.is_set():
            raise InterruptedError("已取消报警复位")
        if not self.simulated:
            if self.guard is None:
                raise RuntimeError("报警复位需要双轴安全输入")
            return self.guard(manual_reset=True)

    def _read_alarms(self, indices, alarms):
        safety = self._reset_safety()
        details = [None, None]
        for i in indices:
            drive = self.drives[i]
            drive.verify()
            if alarms[i] & ALARM_WITH_DETAIL:
                details[i] = drive.alarm_detail()
            validate_alarm_codes(alarms[i], details[i])
        samples = self.snapshots()
        if tuple(s.al for s in samples) != alarms:
            raise ValueError("报警已变化，请重新核对")
        if not all(s.stopped_for_reset for s in samples):
            raise ValueError("报警复位需要两轴静止且无运行任务")
        for i in indices:
            if samples[i].sc & 1 or not samples[i].sc & (1 << 18):
                raise ValueError(f"轴{i+1}必须未使能且驱动器已确认零速")
        if self._reset_safety() != safety or self.cancel.is_set():
            raise InterruptedError("安全输入变化，取消报警复位")
        return AlarmReview(indices, tuple(self.drives), alarms, tuple(details),
                           tuple(s.ip for s in samples), tuple(s.sc for s in samples), safety)

    def review_alarm(self, index=None):
        """Read only. None selects all currently alarmed axes, never a later fault."""
        self._review = None
        if index not in (None, 0, 1):
            raise ValueError("轴号无效")
        samples = self.snapshots()
        selected = (0, 1) if index is None else (index,)
        for i in selected:
            if not samples[i].al and samples[i].alarm_reason:
                raise ValueError(f"轴{i+1} {samples[i].alarm_reason}，请在 Luna 核对")
        indices = tuple(i for i in selected if samples[i].al)
        if not indices:
            label = "双轴" if index is None else f"轴{index+1}"
            raise NoAlarmToClear(f"{label}：当前无报警，无需清除。")
        self._review = self._read_alarms(indices, tuple(s.al for s in samples))
        for i in indices:
            self._display_aux[i] = (self._review.alarms[i], self._review.details[i])
        return self._review

    def cancel_alarm_review(self):
        self._review = None

    def reset_alarms(self, review):
        """One explicit operator confirmation. Revalidate the pair before each AX."""
        pending, self._review = self._review, None
        if pending is None or review is not pending:
            raise ValueError("报警需重新确认")
        cleared = []
        for index in review.indices:
            try:
                if self._read_alarms(review.indices, review.alarms) != review or self.cancel.is_set():
                    raise ValueError("报警、轴位置或安全输入已变化，请重新确认")
                samples = self._reset_one(review, index)
            except Exception as exc:
                if cleared:
                    raise RuntimeError(f"{'、'.join(cleared)}已清除，轴{index+1}未确认清除 · {exc}") from exc
                raise
            cleared.append(f"轴{index+1}")
            self._display_aux.pop(index, None)
            review = replace(review, indices=review.indices[1:],
                             alarms=tuple(s.al for s in samples), states=tuple(s.sc for s in samples),
                             details=tuple(None if i == index else v for i, v in enumerate(review.details)))
        return samples

    def _reset_one(self, review, index):
        self.released[index] = False
        try:
            review.drives[index].opcode(ALARM_RESET)
            # AX is buffered. Only poll feedback, never repeat a write.
            deadline = time.monotonic() + 0.8
            while True:
                samples = self.snapshots()
                sample = samples[index]
                if self._reset_safety() != review.safety or self.cancel.is_set():
                    raise InterruptedError("安全输入变化")
                if not all(s.stopped_for_reset for s in samples) or sample.sc & 1:
                    raise RuntimeError("双轴未保持静止或报警轴已使能")
                other = 1 - index
                if tuple(s.ip for s in samples) != review.positions:
                    raise RuntimeError("轴位置变化，请重新核对")
                if samples[other].sc != review.states[other] or samples[other].al != review.alarms[other]:
                    status = sample.alarm_reason or "回读无报警"
                    raise RuntimeError(f"轴{index+1}{status}，轴{other+1}状态变化，已停止后续复位")
                if not sample.alarm_reason:
                    return samples
                if sample.al not in (0, review.alarms[index]) or time.monotonic() >= deadline:
                    raise RuntimeError(axis_problem(index, sample, stage="复位后仍报故障或警告"))
                self.cancel.wait(0.05)
        except Exception as exc:
            raise RuntimeError(f"清警结果未确认，未重发，请现场核对 · {exc}") from exc

    def teach(self):
        samples = self.snapshots()
        if self.fault or not all(s.ready and s.idle and s.sc & 8 for s in samples):
            raise ValueError("保存点位需要两轴使能、静止且到位")
        for axis, sample in zip(self.axes, samples):
            axis.check_position(sample.ip)
        return [s.ip for s in samples]

    def move(self, targets, *, on_sample=None):
        """Validate both axes before any movement. Never replay a motion write."""
        if self.fault:
            raise ValueError("故障后请停止并重新连接核对状态")
        samples = self.snapshots()
        initial_outputs = [s.output for s in samples]
        for i, target in targets.items():
            sample = samples[i]
            self.axes[i].check_position(sample.ip)
            self.axes[i].check_position(target)
            if sample.al or sample.sc & 4:
                raise ValueError(axis_problem(i, sample, stage="移动前检测到"))
            if not sample.ready or not sample.idle or not self.released[i]:
                raise ValueError(f"轴{i+1}需要使能、无报警、静止并手动解除抱闸")
            if time.monotonic() < self.release_at[i]:
                raise ValueError(f"轴{i+1}正在等待抱闸释放")
        deadline = time.monotonic() + min(self.axes[i].timeout for i in targets)
        stable_since = None
        try:
            for i, target in targets.items():
                if self.guard:
                    self.guard()
                if self.cancel.is_set():
                    raise InterruptedError("已停止运动")
                axis = self.axes[i]
                self.drives[i].prepare(target, axis.acceleration, axis.deceleration, axis.velocity)
            for i in targets:
                if self.guard:
                    self.guard()
                if self.cancel.is_set():
                    raise InterruptedError("已停止运动")
                self.drives[i].opcode(0x67)
            while True:
                if self.guard:
                    self.guard()
                if self.cancel.wait(0.05):
                    raise InterruptedError("已停止运动")
                samples = self.snapshots()
                if on_sample is not None:
                    on_sample(samples)
                for i in targets:
                    if not samples[i].ready:
                        if samples[i].al or samples[i].sc & 4:
                            raise RuntimeError(axis_problem(i, samples[i], stage="运动中检测到"))
                        raise RuntimeError(f"轴{i+1} 运动中失能或就绪信号丢失")
                if any(samples[i].output != initial_outputs[i] for i in targets):
                    raise RuntimeError("运动中驱动器输出状态变化")
                for i, target in targets.items():
                    if self.drives[i].target() != target:
                        raise RuntimeError("驱动器目标位置发生变化")
                    self.axes[i].check_position(samples[i].ip)
                now = time.monotonic()
                if now > deadline:
                    raise TimeoutError("两轴到位超时")
                if all(samples[i].at(target) for i, target in targets.items()):
                    stable_since = stable_since or now
                    if now - stable_since >= 0.4:
                        return samples
                else:
                    stable_since = None
        except Exception as exc:
            self.fault = str(exc)
            try:
                self.stop()
            except Exception as stop_exc:
                raise RuntimeError(f"{exc}；{stop_exc}") from exc
            raise

    def start_move(self, targets):
        return self.move(targets)

    def step(self, index, direction):
        sample = self.snapshots()[index]
        return self.start_move({index: sample.ip + direction * self.axes[index].step})

    def stop(self):
        errors = []
        for i, drive in enumerate(self.drives):
            try:
                drive.stop_motion()
            except Exception as exc:
                errors.append(f"轴{i+1}停止发送失败 {exc}")
        deadline = time.monotonic() + 3
        while self.drives and time.monotonic() < deadline:
            try:
                if all(s.idle for s in self.snapshots()):
                    if not errors:
                        return
                    break
            except Exception as exc:
                errors.append(str(exc))
                break
            time.sleep(0.05)
        if self.drives:
            self.fault = "停止状态待现场确认 " + " / ".join(errors)
            raise RuntimeError(self.fault)

    def disconnect(self):
        if not self.drives:
            return
        samples = self.snapshots()
        if any(not s.idle for s in samples) or not all(self.held):
            raise ValueError("请先停止，并对两轴执行抱闸，再断开连接")
        self.close_connections()
        return samples

    def safe_close(self):
        """Stop, command both holding brakes, wait, then close communication.

        Keep clients available for manual recovery if any step fails.
        """
        if not self.drives:
            return
        errors = []
        try:
            self.stop()
        except Exception as exc:
            errors.append(str(exc))
        for index in range(len(self.drives)):
            try:
                self.brake(index, False)
            except Exception as exc:
                errors.append(f"轴{index + 1}抱闸失败：{exc}")
        time.sleep(max(axis.brake_wait_ms for axis in self.axes) / 1000)
        if errors:
            self.fault = " / ".join(errors)
            raise RuntimeError(self.fault)
        return self.disconnect()

    def close_connections(self):
        """Communication cleanup only; the UI requires local restraint confirmation on faults."""
        self._review = None
        for drive in self.drives:
            drive.close()
        self.drives = []
        self.released = [False, False]
        self.held = [False, False]

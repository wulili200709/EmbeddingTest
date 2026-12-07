"""Manual absolute-position motion. All drive calls belong to one worker thread."""
from __future__ import annotations

import time
import threading
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from common.safe_io import atomic_write_json
from devices.m56_servo import RealDrive, SimDrive, clear_sto_alarm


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

    def enable(self, index):
        sample = self.snapshots()[index]
        if self.fault or sample.al or sample.sc & 4 or not sample.sc & 32768 or not sample.idle:
            raise ValueError("使能需要无报警、静止且 Servo Ready")
        self.drives[index].opcode(0x9f)
        if not self.snapshots()[index].ready:
            raise ValueError("使能状态尚未确认")

    def brake(self, index, release):
        sample = self.snapshots()[index]
        if not sample.idle or (release and (self.fault or not sample.ready)):
            raise ValueError("解除抱闸需要使能且静止；抱闸需要轴已停止")
        axis = self.axes[index]
        self.released[index] = False
        self.held[index] = False
        self.drives[index].brake(release, axis.closed_releases)
        self.released[index] = release
        self.held[index] = not release
        self.release_at[index] = time.monotonic() + axis.brake_wait_ms / 1000

    def reset_sto(self, index):
        self.released[index] = False
        clear_sto_alarm(self.drives[index])

    def teach(self):
        samples = self.snapshots()
        if self.fault or not all(s.ready and s.idle and s.sc & 8 for s in samples):
            raise ValueError("保存点位需要两轴使能、静止且到位")
        for axis, sample in zip(self.axes, samples):
            axis.check_position(sample.ip)
        return [s.ip for s in samples]

    def move(self, targets):
        """Validate both axes before any movement. Never replay a motion write."""
        if self.fault:
            raise ValueError("故障后请停止并重新连接核对状态")
        samples = self.snapshots()
        initial_outputs = [s.output for s in samples]
        for i, target in targets.items():
            sample = samples[i]
            self.axes[i].check_position(sample.ip)
            self.axes[i].check_position(target)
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
                if any(not samples[i].ready for i in targets):
                    raise RuntimeError("运动中发生报警、STO 或失能")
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
        self.disconnect()

    def close_connections(self):
        """Communication cleanup only; the UI requires local restraint confirmation on faults."""
        for drive in self.drives:
            drive.close()
        self.drives = []
        self.released = [False, False]
        self.held = [False, False]

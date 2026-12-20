"""Single-worker recovery session. Alarm acknowledgement never starts a move."""
from pathlib import Path
from threading import Event

from devices.m56_servo import NoAlarmToClear
from services.automatic_motion import PARK_ROLE, MotionProgress, enable_and_release_pair
from services.manual_motion import validate_enable_sample
from .motion import check_safety_inputs, motion_for_runtime, settings_for_runtime


# M56 motor/secondary encoder, feedback deviation and absolute-position alarms.
POSITION_ALARMS = sum(1 << bit for bit in (9, 22, 23, 24, 25, 26, 28))


def positions(samples):
    return tuple(s.ip for s in samples)


def fingerprint(samples):
    return tuple((s.ip, s.al, s.sc, s.output) for s in samples)


class AxisRecovery:
    """Own only the connections opened here. Keep failed shutdowns for manual handling."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.motion = motion_for_runtime(runtime)
        self.panel = runtime._axis_panel
        self.epoch = self.panel.reset_epoch
        self.store = settings_for_runtime(runtime)
        self.product = self.store.points_path.parent
        self.prior_fault = self.motion.fault
        self.cancelled = Event()
        self.opened = False
        self.started = False
        self.completed = False
        self.review = None
        self.stage = "new"
        self.target = None
        self.last = None

    def log(self, text):
        self.runtime.logAppended.emit(f"[双轴安全复位] {text}")

    def cancel(self):
        self.cancelled.set()
        if self.opened:
            self.motion.cancel.set()

    def guard(self, *, manual_reset=False):
        rt = self.runtime
        if (self.cancelled.is_set() or (self.opened and self.motion.cancel.is_set())):
            raise InterruptedError("双轴安全复位已中止")
        if (not rt._axis_runtime_workspace or rt._axis_panel is not self.panel
                or rt._io_controller is not self.panel.io or Path(rt._session.product_dir) != self.product
                or getattr(rt, "_product_io", None) is not None or getattr(rt, "_io_test", None) is not None):
            raise RuntimeError("运行界面、产品或 I/O 连接已变化，请重新核对")
        if getattr(getattr(rt, "_permission_manager", None), "is_locked", False):
            raise RuntimeError("请先处理 NG 锁定")
        # Also catch a brief stop, curtain dropout or pedal edge between worker reads.
        token = check_safety_inputs(rt, manual_reset=True)
        if token != (self.panel, self.epoch):
            raise InterruptedError("安全输入或面板按钮发生变化，请重新核对")
        return token

    def _settings(self):
        if self.store.automatic_mode() != "servo":
            raise ValueError("当前产品未启用实体双轴定位")
        axes = self.store.axes()
        # 'enabled' controls post-inspection parking. This is an explicit manual return.
        target, _ = self.store.park_point(False)
        if target is None:
            raise ValueError("当前产品未示教实体避让点，请先在双轴手动调试中核对并示教")
        for axis, position in zip(axes, target):
            axis.check_position(position)
        return axes, target

    def _stationary(self, samples):
        for i, sample in enumerate(samples):
            self.axes[i].check_position(sample.ip)
            if not sample.stopped_for_reset or not sample.sc & (1 << 18):
                raise RuntimeError(f"轴{i + 1}未确认零速或仍有运行任务")
            if sample.al & POSITION_ALARMS:
                raise RuntimeError(f"轴{i + 1}绝对位置或编码器报警，禁止自动回位，请现场核对")
        return samples

    def _recheck(self):
        self.guard()
        if self._settings() != (self.axes, self.target):
            raise RuntimeError("轴参数或避让点已变化，请重新核对")
        samples = self._stationary(self.motion.snapshots())
        if fingerprint(samples) != self.last:
            raise RuntimeError("位置、报警或驱动器状态已变化，请重新核对")
        self.guard()
        return samples

    def read(self):
        if self.stage != "new" or self.motion.drives:
            raise RuntimeError("上次连接尚未关闭，请先现场核对停止和抱闸状态，并进入双轴手动调试处理")
        self.stage = "reading"
        self.guard()
        self.axes, self.target = self._settings()
        self.panel.release_probe()
        self.guard()
        self.motion.connect(self.axes, False)
        self.opened = True
        self.motion.guard = self.guard
        self.guard()
        samples = self._stationary(self.motion.snapshots())
        self.last = fingerprint(samples)
        try:
            self.review = self.motion.review_alarm()
        except NoAlarmToClear:
            pass
        self._recheck()
        self.stage = "review"
        alarm = self.review.description if self.review else "双轴当前无报警，无需发送清警指令"
        self.log(f"当前 {positions(samples)}，避让点 {self.target}，{alarm}")
        return positions(samples), self.target, alarm

    def acknowledge(self):
        if self.stage != "review":
            raise RuntimeError("请重新读取报警和轴状态")
        self.stage = "checking"
        before = self._recheck()
        if self.review:
            self.log(f"人工确认清除 {self.review.axes} 的已核对报警")
            self.motion.reset_alarms(self.review)
        self.guard()
        samples = self._stationary(self.motion.snapshots())
        if positions(samples) != positions(before):
            raise RuntimeError("清警期间位置发生变化，请现场核对")
        for i, sample in enumerate(samples):
            if sample.alarm_reason:
                raise RuntimeError(f"轴{i + 1}仍有报警或警告，{sample.alarm_reason}")
            validate_enable_sample(i, sample)
        self.last = fingerprint(samples)
        self.guard()
        self.stage = "ready"
        self.log("双轴复核通过，等待独立回位指令")

    def report(self, stage, samples=None, *, detail=""):
        self.runtime.motionProgress.emit(MotionProgress(
            str(self.product), "servo", stage, PARK_ROLE, positions(samples) if samples else None,
            self.target, detail=detail))

    def park(self):
        if self.stage != "ready":
            raise RuntimeError("请先确认报警并完成双轴复核")
        self.stage = "returning"
        samples = self._recheck()
        start = positions(samples)
        self.started = True
        try:
            if start != self.target:
                self.log(f"人工确认回位，当前位置 {start}，目标 {self.target}")
                samples = enable_and_release_pair(self.motion, self.guard, self.report)
                if positions(samples) != start or any(s.alarm_reason for s in samples):
                    raise RuntimeError("使能或松闸期间位置或报警发生变化，取消回位")
                self.guard()
                self.report("parking", samples)
                self.motion.move(dict(enumerate(self.target)),
                                 on_sample=lambda pair: self.report("parking", pair))
                self.guard()
                if not all(s.at(p) for s, p in zip(self.motion.snapshots(), self.target)):
                    raise RuntimeError("避让点到位复核失败")
            else:
                self.log("双轴已在避让点，跳过使能、松闸和移动")
        finally:
            # Never retry a movement, including when its reply was lost.
            try:
                final = self.motion.safe_close()
            except Exception as exc:
                raise RuntimeError(f"停止或抱闸未确认，请保持停机并现场核对，{exc}") from exc
        self.guard()
        self._stationary(final)
        if positions(final) != self.target or any(s.alarm_reason for s in final):
            raise RuntimeError("停止后位置或轴状态异常，请现场核对")
        self.completed = True
        self.stage = "done"
        self.report("recovered", final)
        self.log(f"已回避让点 {self.target}，已下发抱闸并断开通讯，未启动检测")

    def close(self):
        # A failed safe_close deliberately retains the drive connections.
        try:
            if self.opened:
                self.motion.guard = None
                if not self.started:
                    self.motion.close_connections()
        finally:
            if not self.completed and not self.motion.fault:
                uncertain = self.stage in ("checking", "returning")
                self.motion.fault = self.prior_fault or ("避让点复位未完成" if uncertain else "")

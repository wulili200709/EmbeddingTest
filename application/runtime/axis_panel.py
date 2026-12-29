"""Dual-axis cabinet. The safety relay and STO perform the physical emergency stop."""
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from functools import partial

from devices.di_poller import DiEvent
from services.machine_io import PanelState, SingleCycleTrigger, inputs, safety_ready
from services.manual_motion import ManualMotion, axis_problem, monitor_feedback
from .motion import settings_for_runtime, _new_cycle, request_motion_stop
from .capture_channels import runtime_capture_plan
from .workflow import resolve_workflow


@dataclass(frozen=True)
class _SingleRequest:
    source: str
    issued_at: float

    def expired(self):
        # Don't start from a delayed Qt event after the operator has moved on.
        return time.monotonic() - self.issued_at > 1.0


class AxisPanel:
    def __init__(self, runtime, controller):
        self.runtime = runtime
        self.io = controller
        self.state = PanelState()
        self.reset_epoch = 0
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.probe_lock = threading.Lock()
        self.probe = ManualMotion()
        self.armed = False
        self.pending = None
        mapping = getattr(controller, "mapping", None)
        self.single_cycle = getattr(mapping, "axis_trigger_mode", None) == "start_or_pedal"
        self._cycle_input = SingleCycleTrigger()
        self.running = False
        self.inspecting = False
        self.draining = False
        self.active = False
        self.interruption = ""
        self.last_lamps = None
        self._test_lamps = {}
        self.ng_box_level = None
        self.ng_box_candidate = None
        self.threads = [threading.Thread(target=fn, daemon=True, name=fn.__name__)
                        for fn in (self._panel_inputs, self._servo_diagnostics)]

    def log(self, text):
        self.runtime.logAppended.emit(f"[双轴] {text}")

    def start(self):
        try:
            for thread in self.threads:
                thread.start()
        except Exception:
            self.closed.set()
            for thread in self.threads:
                if thread.is_alive():
                    thread.join()
            raise

    def stop(self):
        with self.lock:
            self._cancel_io_test()
            self.reset_epoch += 1
            self.armed = False
            self.pending = None
            self._cycle_input.reset()
            self.end_lamp_test()
            self.ng_box_level = None
            self.ng_box_candidate = None
            if self.active:
                request_motion_stop(self.runtime)

    def close(self):
        self.stop()
        self.closed.set()
        for thread in self.threads:
            thread.join()
        try:
            self.io.set_outputs(dict(run_led=False, stop_led=self.state.stop_lamp(self.io.mapping, running=False),
                                     reset_led=False))
        except Exception as exc:
            self.log(f"停止灯输出失败：{exc}")

    def release_probe(self):
        with self.probe_lock:
            self.probe.close_connections()

    def _servo_diagnostics(self):
        last = None
        try:
            while not self.closed.is_set():
                with self.probe_lock:
                    if (self.active or getattr(self.runtime, "_manual_motion_active", False)
                            or getattr(self.runtime, "_product_io", None) is not None
                            or getattr(getattr(self.runtime, "_axis_motion", None), "drives", None)):
                        self.probe.close_connections()
                        last = None
                    else:
                        try:
                            axes = settings_for_runtime(self.runtime).axes()
                            if axes != self.probe.axes:
                                self.probe.close_connections()
                            samples = (self.probe.snapshots() if self.probe.drives
                                       else self.probe.connect(axes, False))
                            samples = self.probe.display_snapshots(samples=samples)
                            # Position jitter must not turn a held fault into repeated alarm messages.
                            key = tuple((s.al, s.alarm_aux, s.sc) for s in samples)
                            message = "通信已连接 " + monitor_feedback(samples)
                        except Exception as exc:
                            self.probe.close_connections()
                            key = message = f"通信异常：{exc}"
                        if key != last:
                            self.log(message)
                            last = key
                self.closed.wait(1)
        finally:
            self.release_probe()

    def _cancel_io_test(self):
        job = getattr(self.runtime, "_product_io", None)
        if job is not None:
            job.cancel()
        test = getattr(self.runtime, "_io_test", None)
        if test is not None:
            test.cancel.set()

    def _panel_inputs(self):
        last_error = None
        while not self.closed.is_set():
            try:
                self.poll(inputs(self.io), time.monotonic())
                last_error = None
            except Exception as exc:
                with self.lock:
                    self._cancel_io_test()
                    self.reset_epoch += 1
                    self.state = PanelState()
                    self.pending = None
                    self._cycle_input.reset()
                    self._test_lamps.clear()
                    self.ng_box_level = None
                    self.ng_box_candidate = None
                    self.last_lamps = None
                    if self.active:
                        request_motion_stop(self.runtime)
                if str(exc) != last_error:
                    self.log(f"I/O 故障，禁止自动运行：{exc}")
                    last_error = str(exc)
            self.closed.wait(0.02)

    def _sample_ng_box(self, active, now, sampled_at):
        if self.ng_box_level is None:
            self.ng_box_level = active
            self.runtime.ngBoxSignalChanged.emit(active)
        elif active == self.ng_box_level:
            self.ng_box_candidate = None
        elif self.ng_box_candidate is None:
            # Compare the first sample, before debounce, with the scheduler's NG time.
            self.ng_box_candidate = (now, sampled_at)
        elif now - self.ng_box_candidate[0] >= 0.05:
            event = DiEvent("ng_box", active, self.ng_box_level,
                            "rising" if active else "falling", self.ng_box_candidate[1])
            self.ng_box_level = active
            self.ng_box_candidate = None
            self.runtime._ngBoxEvent.emit(event)

    def _ng_locked(self):
        manager = getattr(self.runtime, "_permission_manager", None)
        return manager is not None and manager.is_locked

    def lamp_test_status(self):
        with self.lock:
            if self.closed.is_set() or not self.io.is_open or not self.state.safety:
                return "not_ready"
            if (self.active or self.running or self.inspecting or self.pending is not None
                    or getattr(self.runtime, "_manual_motion_active", False)):
                return "busy"
            return "manual" if self._test_lamps else "auto"

    def _sync_lamps(self, now):
        # All lamp writes share the panel lock. Keep sampling DI even during a lamp test.
        if self._test_lamps and self.lamp_test_status() != "manual":
            self._test_lamps.clear()
        running = self.running and self.state.safety and not self.runtime._axis_stop_requested.is_set()
        lamps = self.state.lamps(running, self.draining and self.inspecting, now, self.io.mapping)
        lamps.update(self._test_lamps)
        if lamps != self.last_lamps:
            try:
                self.io.set_outputs(lamps)
            except Exception:
                self._test_lamps.clear()
                self.last_lamps = None
                raise
            self.last_lamps = lamps

    def test_lamp(self, name, on):
        with self.lock:
            if name not in ("run_led", "stop_led", "reset_led"):
                raise ValueError(name)
            if self.lamp_test_status() not in ("auto", "manual"):
                return False
            self._test_lamps[name] = bool(on)
            if on and name in ("run_led", "stop_led"):
                # Switch both LEDs in a single board-word write.
                other = "stop_led" if name == "run_led" else "run_led"
                self._test_lamps[other] = False
            self._sync_lamps(time.monotonic())
            return True

    def end_lamp_test(self):
        with self.lock:
            if not self._test_lamps:
                return
            self._test_lamps.clear()
            if self.closed.is_set() or not self.io.is_open:
                self.last_lamps = None
                return
            try:
                self._sync_lamps(time.monotonic())
            except Exception as exc:
                # The next successful poll must retry, even if the DI word did not change.
                self.log(f"恢复按钮盒自动灯控失败，将在下次采样重试：{exc}")

    def cancel_single_request(self):
        with self.lock:
            if self.single_cycle:
                self._cycle_input.reset()
                self.pending = None
                if self.active and not self.running:
                    request_motion_stop(self.runtime)

    def _single_allowed(self):
        return (self.armed and not self.closed.is_set() and self.io.is_open
                and getattr(self.runtime, "_axis_runtime_workspace", False) is True
                and not getattr(self.runtime, "_manual_motion_active", False)
                and self.state.safety and not self.state.stop
                and not self._test_lamps and not self._ng_locked())

    def check_single_start(self, fresh):
        if (not self._single_allowed() or self.draining or not safety_ready(fresh)
                or not fresh.get("curtain_clear") or fresh.get("machine_off", True)
                or fresh.get("reset_button") or self.runtime._axis_stop_requested.is_set()):
            raise RuntimeError("单件启动条件已变化，请确认设备状态后重新触发")

    def check_camera_debug(self, epoch):
        """Check an idle cabinet without starting a cycle or touching either drive."""
        rt = self.runtime
        with self.lock:
            if (rt._axis_panel is not self or rt._io_controller is not self.io
                    or rt.io_profile != "axis" or rt._product_io is not None
                    or self.active or self.running or self.inspecting or self.pending is not None
                    or rt._panel_cycle is not None or not self._single_allowed()
                    or epoch != self.reset_epoch or rt._axis_stop_requested.is_set()):
                raise RuntimeError("请确认双轴已停止自动运行、相机和安全输入已就绪，再单独触发")
            motion = getattr(rt, "_axis_motion", None)
            if motion and (motion.drives or motion.fault):
                raise RuntimeError("双轴仍在操作中或有待确认的故障")
            levels = inputs(self.io)
            if (not safety_ready(levels) or levels.get("machine_off", True)
                    or any(levels.get(k) for k in ("machine_on", "foot_switch", "reset_button"))):
                raise RuntimeError("请确认安全输入并松开面板按钮和脚踏")

    def _poll_single(self, values, now):
        allowed = self._single_allowed()
        if not allowed:
            self.cancel_single_request()
        busy = self.active or getattr(self.runtime, "_busy", False)
        if busy:
            self.pending = None
        source = self._cycle_input.sample(values, now, eligible=allowed and not busy and self.pending is None)
        if source:
            self.pending = _SingleRequest(source, time.monotonic())
            self.runtime._panelStart.emit(self.pending)

    def poll(self, values, now):
        sampled_at = time.time()
        with self.lock:
            previous = self.state.previous
            was_safe, was_stopped = self.state.safety, self.state.stop
            waiting = (not self.single_cycle and self.running and not self.inspecting and not self.draining
                       and not self.runtime._axis_stop_requested.is_set() and not self._ng_locked())
            edge = self.state.sample(values, now, waiting=waiting)
            if self.state.stop or not self.state.safety:
                self._cancel_io_test()
            # Invalidate a displayed alarm confirmation even if the signal recovers.
            if ((was_safe and not self.state.safety) or (not was_stopped and self.state.stop)
                    or any(values.get(k) and not (previous or {}).get(k)
                           for k in ("machine_on", "foot_switch", "reset_button"))):
                self.reset_epoch += 1
            if was_safe and not self.state.safety:
                if self.single_cycle:
                    missing = [key for key in ("safety_ok", "curtain_clear") if not values.get(key)]
                    blocked = "、".join(f"DI{self.io.mapping.get_input(key).channel}" for key in missing)
                    self.log(f"{blocked} 未就绪，禁止启动，已取消待处理的单件请求")
                else:
                    self.log("安全输入未就绪，请检查光栅和设备状态")
                if getattr(self.runtime, "_manual_motion_active", False):
                    motion = getattr(self.runtime, "_axis_motion", None)
                    if motion and not motion.simulated:
                        motion.cancel.set()
            if values.get("reset_button"):
                self.pending = None
            if not self.state.safety:
                self.pending = None
                if self.active:
                    reason = "光栅未就绪" if not values.get("curtain_clear", True) else "安全反馈未就绪"
                    self.interruption = self.interruption or reason
                    cycle = getattr(self.runtime, "_panel_cycle", None)
                    if cycle is not None:
                        cycle.safety_input_loss = reason
                    request_motion_stop(self.runtime)
            if self.state.stop:
                self.pending = None
                if self.active:
                    self.draining = True
                    if not self.running:
                        self.interruption = self.interruption or "收到停止请求"
                        request_motion_stop(self.runtime)
            job = getattr(self.runtime, "_product_io", None)
            if job is not None:
                self.pending = None
                job.sample_panel(self, values, now)
            elif self.single_cycle:
                self._poll_single(values, now)
            elif edge and not self.active and self.pending is None and not getattr(self.runtime, "_busy", False):
                if not was_safe or not self.state.safety:
                    self.log("启动被拒绝，请确认光栅无遮挡、设备就绪后再按启动")
                elif not self.armed or getattr(self.runtime, "_manual_motion_active", False):
                    self.log("启动被拒绝，请先关闭调试并连接运行相机")
                elif self._ng_locked():
                    self.log("启动被拒绝，请先处理 NG 入盒锁定")
                else:
                    self.pending = object()
                    self.runtime._panelStart.emit(self.pending)
            self._sync_lamps(now)
            if self.armed and "ng_box" in values:
                self._sample_ng_box(values["ng_box"], now, sampled_at)

        # Use the poller's existing logical levels. Never read the board for diagnostics.
        keys = ("safety_ok", "curtain_clear", "machine_off")
        if previous is None or any(previous.get(key) != values.get(key) for key in keys):
            try:
                changed = getattr(self.runtime, "axisInputsChanged", None)
                if changed is not None:
                    changed.emit()
                levels = " ".join(f"{key}={int(values[key])}" for key in keys if key in values)
                self.log(f"输入采样 {datetime.fromtimestamp(sampled_at).isoformat(timespec='milliseconds')} {levels}")
            except Exception:
                # A failed diagnostic write is not a board read failure.
                pass

    def accept(self, token):
        with self.lock:
            if token is None or token is not self.pending or not self.armed or self.closed.is_set():
                return
            self.pending = None
            job, description = self.run, "双轴连续检测"
            if self.single_cycle:
                if (not isinstance(token, _SingleRequest) or self.active or getattr(self.runtime, "_busy", False)
                        or not self._single_allowed() or token.expired()):
                    self.log("单件请求已失效，请松开绿钮和脚踏后重新触发")
                    return
                job, description = partial(self.run, token), "双轴单件检测"
            self.interruption = ""
            self.active = True
            self.draining = False
            if not self.runtime._submit_trigger_task(job, description=description):
                self.active = False

    def _take_inspection_trigger(self):
        if self._ng_locked():
            self.state.pedal_pending = False
            return False
        article = self.state.present and not self.state.consumed
        if not (article or self.state.pedal_pending):
            return False
        fresh = inputs(self.io)
        pedal = self.state.pedal_pending
        self.state.pedal_pending = False
        if fresh["machine_off"]:
            self.draining = True
            return False
        if not safety_ready(fresh):
            raise RuntimeError("安全信号丢失，请现场确认并重新启动")
        if fresh.get("reset_button"):
            return False
        if article and fresh.get("article_present", False):
            self.state.consumed = True
            return True
        return pedal

    def run(self, request=None):
        runtime = self.runtime
        cycle = None
        error = ""
        completed = False
        try:
            if self.single_cycle:
                if not isinstance(request, _SingleRequest) or request.expired():
                    raise RuntimeError("单件请求已失效，请重新触发")
                self.check_single_start(inputs(self.io))
                self.log("脚踏请求单件检测" if request.source == "foot_switch" else "绿钮请求单件检测")
            self.release_probe()
            store = settings_for_runtime(runtime)
            if store.automatic_mode() != "servo":
                raise ValueError("请将当前产品设置为实体双轴定位")
            if runtime._reject_pending_ng():
                raise ValueError("请先处理 NG 锁定")
            runtime._reload_runtime_context()
            workflow, roles = resolve_workflow(runtime, runtime._required_roles())
            plan = runtime_capture_plan(runtime, configured_roles=roles)
            channels = [c.to_mapping() for c in plan.channels_for_roles(roles)]
            if workflow:
                channels = workflow.order_channels(channels, roles)
            from .execution import _precheck_for_capture_channels
            ok, reason = _precheck_for_capture_channels(runtime, channels)
            if not ok:
                raise ValueError(reason)
            if self.draining:
                return
            cycle = _new_cycle(runtime, store, "servo", [c["role"] for c in channels])
            if workflow:
                cycle.workflow = workflow
            if set(cycle.points) != set(roles):
                raise ValueError("示教通道与检测通道不一致")
            if self.single_cycle:
                if request.expired():
                    raise RuntimeError("单件预检耗时过长，请松开绿钮和脚踏后重新触发")
                self.check_single_start(inputs(self.io))
            cycle.start()
            cycle.check()
            runtime._panel_cycle = cycle
            waiting_stage = "waiting"
            if not self.single_cycle:
                self.running = True
                self.log("双轴就绪，等待检测触发")
                cycle.report(waiting_stage)
            while not self.draining:
                cycle.check()
                samples = cycle.motion.snapshots()
                for i, sample in enumerate(samples):
                    cycle.axes[i].check_position(sample.ip)
                    if not sample.ready or not sample.idle or not cycle.motion.released[i]:
                        if sample.al or sample.sc & 4:
                            raise RuntimeError(axis_problem(i, sample, stage="等待检测时发现"))
                        raise RuntimeError(f"轴{i+1}不就绪，{sample.state_text}（{sample.codes}）")
                with self.lock:
                    if self.draining or not self.state.safety:
                        break
                    if self.single_cycle:
                        self.check_single_start(inputs(self.io))
                        cycle.check()
                        self.running = self.inspecting = True
                    else:
                        self.inspecting = self._take_inspection_trigger()
                if not self.inspecting:
                    stage = "waiting_ng_box" if self._ng_locked() else "waiting"
                    if stage != waiting_stage or cycle.positions != tuple(s.ip for s in samples):
                        waiting_stage = stage
                        cycle.report(stage, samples)
                    time.sleep(0.08)
                    continue
                outcome = runtime._run_trigger()
                self.inspecting = False
                if outcome is None or outcome.error_message or outcome.final_result not in ("OK", "NG"):
                    raise RuntimeError(getattr(outcome, "error_message", "") or "本轮检测未完成")
                if self.single_cycle:
                    completed = True
                    break
                waiting_stage = "waiting_ng_box" if self._ng_locked() else "waiting"
                cycle.report(waiting_stage)
        except Exception as exc:
            error = str(exc)
            if self.interruption and self.interruption not in error:
                error = f"{self.interruption}，{error}"
            self.log(f"运行中止：{error}")
        finally:
            runtime._panel_cycle = None
            try:
                if cycle:
                    cycle.finish()
            except Exception as exc:
                error = f"停止或抱闸失败：{exc}"
                self.log(error)
            finally:
                with self.lock:
                    self.running = self.active = self.inspecting = False
                    self.state.pedal_pending = False
                    self._cycle_input.reset()
                if cycle:
                    stage = "complete" if completed else "offline"
                    cycle.report("error" if error else stage, detail=error)
                if not error:
                    if self.single_cycle:
                        self.log("单件检测已结束" if completed else "单件启动已取消")
                    else:
                        self.log("连续检测已停止")

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager

from .io_controller import IoController


class TowerLightController:
    """State-oriented controller for the red/green/blue tower light."""

    _BLUE_HALF_PERIOD_S = 0.25

    def __init__(
        self,
        io: IoController,
        *,
        ok_flash_ms: int = 200,
        ng_flash_ms: int = 200,
        ng_buzzer_ms: int = 500,
        idle_blue_delay_s: float = 30.0,
        blink_while_inspecting: bool = True,
    ) -> None:
        self.io = io
        self._blink_while_inspecting = blink_while_inspecting
        self._lock = threading.Lock()
        self.update_timing(ok_flash_ms=ok_flash_ms, ng_flash_ms=ng_flash_ms,
                           ng_buzzer_ms=ng_buzzer_ms, idle_blue_delay_s=idle_blue_delay_s)
        self._flash_timer: threading.Timer | None = None
        self._idle_timer: threading.Timer | None = None
        self._buzzer_timer: threading.Timer | None = None
        self._buzzer_token: object | None = None
        self._state = "off"

    def update_timing(self, *, ok_flash_ms, ng_flash_ms, ng_buzzer_ms, idle_blue_delay_s):
        """Change future timings without replaying a result or cutting a pulse short."""
        with self._lock:
            self.ok_flash_s = max(0.01, float(ok_flash_ms) / 1000.0)
            self.ng_flash_s = max(0.01, float(ng_flash_ms) / 1000.0)
            self.ng_buzzer_s = max(0.0, float(ng_buzzer_ms) / 1000.0)
            self.idle_blue_delay_s = max(0.0, float(idle_blue_delay_s))

    @property
    def state(self) -> str:
        return self._state

    @contextmanager
    def lamp_test(self, io):
        """Serialize an idle diagnostic with automatic writes, including delayed idle blue."""
        if io is not self.io or not self._lock.acquire(blocking=False):
            raise RuntimeError("三色灯控制器忙或连接已变化，请稍后重试")
        try:
            if (self._state not in ("off", "waiting", "post_result")
                    or self._flash_timer is not None or self._buzzer_timer is not None):
                raise RuntimeError("三色灯正在指示检测结果，请等待指示结束")
            yield
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            self._cancel_flash_timer_locked()
            self._cancel_idle_timer_locked()
            self._cancel_buzzer_timer_locked()
            self._set_buzzer_safely(False)
            if self._state == "inspecting" and self._blink_while_inspecting:
                self.io.set_tower_light(blue=False)
                self._state = "off"

    def all_off(self) -> None:
        with self._lock:
            self._cancel_flash_timer_locked()
            self._cancel_idle_timer_locked()
            self._cancel_buzzer_timer_locked()
            self.io.tower_all_off()
            self._set_buzzer_safely(False)
            self._state = "off"

    def enter_waiting(self) -> None:
        with self._lock:
            self._cancel_flash_timer_locked()
            self._cancel_idle_timer_locked()
            self._cancel_buzzer_timer_locked()
            self.io.set_tower_light(red=False, green=False, blue=True)
            self._set_buzzer_safely(False)
            self._state = "waiting"

    def enter_inspecting(self, *, positioned: bool = False) -> None:
        with self._lock:
            self._cancel_flash_timer_locked()
            self._cancel_idle_timer_locked()
            self._cancel_buzzer_timer_locked()
            self.io.tower_all_off()
            self._set_buzzer_safely(False)
            self._state = "inspecting"
            if self._blink_while_inspecting and not positioned:
                self._schedule_blue_locked(True)

    def _schedule_blue_locked(self, on: bool) -> None:
        # The first half-cycle is dark so the transition from steady blue
        # is visible immediately. Results cancel the same timer under the lock.
        timer = threading.Timer(self._BLUE_HALF_PERIOD_S, self._blink_blue, args=(on,))
        timer.daemon = True
        self._flash_timer = timer
        timer.start()

    def _blink_blue(self, on: bool) -> None:
        with self._lock:
            if self._flash_timer is not threading.current_thread() or self._state != "inspecting":
                return
            self._flash_timer = None
            try:
                self.io.set_tower_light(blue=on)
            except Exception:
                logging.getLogger(__name__).exception("检测中蓝灯输出失败，停止闪烁")
                return
            self._schedule_blue_locked(not on)

    def show_ok(self, *, flash_ms=None) -> None:
        duration = self.ok_flash_s if flash_ms is None else flash_ms / 1000.0
        self._flash_result(color="green", state_name="ok", flash_s=duration)

    def show_ng(self, *, flash_ms=None, buzzer_ms=None) -> None:
        duration = self.ng_flash_s if flash_ms is None else flash_ms / 1000.0
        buzzer = self.ng_buzzer_s if buzzer_ms is None else buzzer_ms / 1000.0
        self._flash_result(color="red", state_name="ng", flash_s=duration)
        if buzzer > 0.0:
            self._pulse_buzzer(buzzer)

    def schedule_idle_waiting(self) -> None:
        with self._lock:
            self._schedule_idle_locked()

    def _schedule_idle_locked(self) -> None:
        self._cancel_idle_timer_locked()
        if self.idle_blue_delay_s <= 0:
            self._show_idle_blue_locked()
            return
        timer = threading.Timer(self.idle_blue_delay_s, self._finish_idle_delay)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _finish_idle_delay(self) -> None:
        with self._lock:
            if self._idle_timer is not threading.current_thread():
                return
            self._idle_timer = None
            self._show_idle_blue_locked()

    def _show_idle_blue_locked(self) -> None:
        # Returning to blue changes lamps only. The NG buzzer owns its own
        # deadline and can outlast both the red flash and the idle delay.
        self.io.set_tower_light(red=False, green=False, blue=True)
        self._state = "waiting"

    def _flash_result(self, *, color: str, state_name: str, flash_s: float) -> None:
        with self._lock:
            self._cancel_flash_timer_locked()
            self._cancel_idle_timer_locked()
            if self._cancel_buzzer_timer_locked():
                self._set_buzzer_safely(False)
            self.io.tower_all_off()
            if color == "green":
                self.io.set_tower_light(green=True)
            elif color == "red":
                self.io.set_tower_light(red=True)
            else:
                raise ValueError(f"unsupported tower light color: {color}")
            self._state = state_name

            timer = threading.Timer(max(0.01, float(flash_s)), self._finish_flash_and_schedule_idle)
            timer.daemon = True
            self._flash_timer = timer
            timer.start()

    def _pulse_buzzer(self, duration_s: float) -> None:
        duration = max(0.0, float(duration_s))
        with self._lock:
            self._cancel_buzzer_timer_locked()
            if duration <= 0.0:
                self._set_buzzer_safely(False)
                return
            self._set_buzzer_safely(True)
            token = object()
            timer = threading.Timer(duration, self._finish_buzzer_pulse, args=(token,))
            timer.daemon = True
            self._buzzer_token = token
            self._buzzer_timer = timer
            timer.start()

    def _finish_buzzer_pulse(self, token: object) -> None:
        with self._lock:
            if token is not self._buzzer_token:
                return
            self._set_buzzer_safely(False)
            self._buzzer_timer = None
            self._buzzer_token = None

    def _set_buzzer_safely(self, on: bool) -> None:
        try:
            self.io.set_buzzer(bool(on))
        except Exception:
            pass

    def _finish_flash_and_schedule_idle(self) -> None:
        with self._lock:
            if self._flash_timer is not threading.current_thread():
                return
            self.io.tower_all_off()
            self._state = "post_result"
            self._flash_timer = None
            self._schedule_idle_locked()

    def _cancel_flash_timer_locked(self) -> None:
        if self._flash_timer is not None:
            self._flash_timer.cancel()
            self._flash_timer = None

    def _cancel_idle_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _cancel_buzzer_timer_locked(self) -> bool:
        had_timer = self._buzzer_timer is not None
        if self._buzzer_timer is not None:
            self._buzzer_timer.cancel()
            self._buzzer_timer = None
        self._buzzer_token = None
        return had_timer

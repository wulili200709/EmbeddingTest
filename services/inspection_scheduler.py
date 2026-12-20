from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from .permission_manager import PermissionManager
from .run_state import RunState, RunStateMachine


@dataclass(frozen=True)
class StartDecision:
    allowed: bool
    reason: str = ""


class InspectionScheduler:
    """Coordinate runtime state, trigger gating, and NG release consumption."""

    def __init__(
        self,
        state_machine: RunStateMachine,
        permission_manager: PermissionManager,
        lock_on_ng: bool = True,
    ) -> None:
        self.state_machine = state_machine
        self.permission_manager = permission_manager
        self._lock_on_ng = bool(lock_on_ng)
        self._interlock_guard = threading.Lock()
        self._ng_locked_at = float("inf")
        if permission_manager.is_locked:
            self._ng_locked_at = time.time()
            self.state_machine.transition_to(RunState.LockedByNg)
        elif permission_manager.has_pending_release:
            self.state_machine.transition_to(RunState.ReleasedPendingConsume)

    @property
    def state(self) -> RunState:
        return self.state_machine.state

    def can_accept_trigger(self) -> StartDecision:
        if self.permission_manager.is_locked:
            return StartDecision(False, "system is locked by NG")
        if self.state not in {RunState.WaitingTrigger, RunState.ReleasedPendingConsume}:
            return StartDecision(False, f"state={self.state} does not allow a new trigger")
        return StartDecision(True)

    def try_release_ng_lock(self, password: str) -> bool:
        if not self.permission_manager.try_release_once(password):
            return False
        if self.state == RunState.LockedByNg:
            self.state_machine.transition_to(RunState.ReleasedPendingConsume)
        return True

    def release_from_ng_box(self, timestamp: float) -> bool:
        with self._interlock_guard:
            if self.state != RunState.LockedByNg or timestamp <= self._ng_locked_at:
                return False
            if not self.permission_manager.release_after_ng_box_confirmation():
                return False
            self.state_machine.transition_to(RunState.ReleasedPendingConsume)
            return True

    def _lock_for_ng(self) -> None:
        with self._interlock_guard:
            self._ng_locked_at = time.time()
            self.permission_manager.lock_for_ng()
            self.state_machine.transition_to(RunState.LockedByNg)

    def begin_precheck(self, *, capture_order=None) -> StartDecision:
        decision = self.can_accept_trigger()
        if decision.allowed:
            self.state_machine.set_capture_order(capture_order)
        return decision

    def on_precheck_failed(self) -> None:
        if self.state == RunState.ReleasedPendingConsume:
            return
        if self.state == RunState.Error:
            self.state_machine.transition_to(RunState.WaitingTrigger)

    def on_capture_started(self, camera_index: int) -> None:
        self._consume_release_if_needed()
        if int(camera_index) == 1:
            self.state_machine.transition_to(RunState.CapturingCam1)
            return
        if int(camera_index) == 2:
            self.state_machine.transition_to(RunState.CapturingCam2)
            return
        if int(camera_index) == 3:
            self.state_machine.transition_to(RunState.CapturingCam3)
            return
        if int(camera_index) == 4:
            self.state_machine.transition_to(RunState.CapturingCam4)
            return
        raise ValueError(f"unsupported camera index: {camera_index}")

    def on_inspecting_started(self) -> None:
        self._consume_release_if_needed()
        self.state_machine.transition_to(RunState.Inspecting)

    def on_aggregating_started(self) -> None:
        self.state_machine.transition_to(RunState.Aggregating)

    def on_completed(self, *, final_ok: bool) -> None:
        if final_ok:
            self.state_machine.transition_to(RunState.CompletedOk)
            self.permission_manager.reset_after_success()
            self.state_machine.transition_to(RunState.WaitingTrigger)
            return

        self.state_machine.transition_to(RunState.CompletedNg)
        if self._lock_on_ng:
            self._lock_for_ng()
            return
        self.permission_manager.reset_after_success()
        self.state_machine.transition_to(RunState.WaitingTrigger)

    def on_error(self, *, lock_as_ng: bool = True) -> None:
        if self.state != RunState.Error:
            self.state_machine.transition_to(RunState.Error)
        should_lock = bool(lock_as_ng and self._lock_on_ng)
        if should_lock:
            self._lock_for_ng()
        else:
            self.permission_manager.reset_after_success()
            self.state_machine.transition_to(RunState.WaitingTrigger)

    def reset_to_waiting(self) -> None:
        if self.permission_manager.is_locked:
            raise RuntimeError("cannot reset to waiting while system is locked")
        if self.state == RunState.Error:
            self.state_machine.transition_to(RunState.WaitingTrigger)

    def _consume_release_if_needed(self) -> None:
        consumed = self.permission_manager.consume_release_if_needed()
        if consumed and self.state == RunState.ReleasedPendingConsume:
            return

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable

from .io_controller import IoController
from .nkio_errors import NkioBusyError, NkioError


@dataclass(frozen=True)
class DiEvent:
    name: str
    state: bool
    previous_state: bool
    edge: str  # "rising" | "falling" | "change"
    timestamp: float


DiCallback = Callable[[DiEvent], None]


class DiPoller:
    """Poll DI inputs, apply debounce, and emit stable edge events."""

    def __init__(
        self,
        io: IoController,
        *,
        input_names: Iterable[str] | None = None,
        poll_interval_ms: int = 20,
        debounce_ms: int = 50,
        busy_retry_count: int = 3,
        busy_retry_delay_ms: int = 5,
    ) -> None:
        self.io = io
        self.input_names = list(input_names) if input_names is not None else list(io.mapping.di_names())
        self.poll_interval_s = max(0.001, float(poll_interval_ms) / 1000.0)
        self.debounce_s = max(0.0, float(debounce_ms) / 1000.0)
        self.busy_retry_count = max(0, int(busy_retry_count))
        self.busy_retry_delay_s = max(0.0, float(busy_retry_delay_ms) / 1000.0)

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._on_change: list[DiCallback] = []
        self._on_rising: list[DiCallback] = []
        self._on_falling: list[DiCallback] = []

        self._stable_state: dict[str, bool] = {}
        self._candidate_state: dict[str, bool] = {}
        self._candidate_since: dict[str, float] = {}
        self._ng_box_candidate_at = 0.0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        if not self.io.is_open:
            raise RuntimeError("IoController must be open before starting DiPoller")
        self._stop_event.clear()
        self._initialize_states()
        self._thread = threading.Thread(target=self._run_loop, name="DiPoller", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = 1.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        self._thread = None

    def set_callback(self, callback: DiCallback) -> None:
        self._on_change = [callback]

    def add_change_callback(self, callback: DiCallback) -> None:
        self._on_change.append(callback)

    def add_rising_callback(self, callback: DiCallback) -> None:
        self._on_rising.append(callback)

    def add_falling_callback(self, callback: DiCallback) -> None:
        self._on_falling.append(callback)

    def snapshot(self) -> dict[str, bool]:
        with self._lock:
            return dict(self._stable_state)

    def _initialize_states(self) -> None:
        now = time.perf_counter()
        with self._lock:
            self._stable_state.clear()
            self._candidate_state.clear()
            self._candidate_since.clear()
            for name in self.input_names:
                state = self._read_input_with_busy_retry(name)
                self._stable_state[name] = state
                self._candidate_state[name] = state
                self._candidate_since[name] = now

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            now = time.perf_counter()
            for name in self.input_names:
                try:
                    self._process_input(name, now)
                except NkioError:
                    # A transient board error must not terminate the DI thread.
                    # The next polling cycle retries naturally; stable/candidate
                    # state is intentionally left untouched for debounce safety.
                    continue
            self._stop_event.wait(self.poll_interval_s)

    def _process_input(self, name: str, now: float) -> None:
        # A pre-lock edge must not become a fresh confirmation during debounce.
        sampled_at = time.time() if name == "ng_box" else None
        raw_state = self._read_input_with_busy_retry(name)
        event: DiEvent | None = None

        with self._lock:
            stable = self._stable_state[name]
            candidate = self._candidate_state[name]

            if raw_state != candidate:
                self._candidate_state[name] = raw_state
                self._candidate_since[name] = now
                if sampled_at is not None:
                    self._ng_box_candidate_at = sampled_at
                return

            if raw_state == stable:
                return

            stable_for = now - self._candidate_since[name]
            if stable_for < self.debounce_s:
                return

            self._stable_state[name] = raw_state
            edge = "rising" if raw_state and not stable else "falling"
            event = DiEvent(
                name=name,
                state=raw_state,
                previous_state=stable,
                edge=edge,
                timestamp=self._ng_box_candidate_at if name == "ng_box" else time.time(),
            )

        if event is not None:
            self._emit_event(event)

    def _read_input_with_busy_retry(self, name: str) -> bool:
        for retry_index in range(self.busy_retry_count + 1):
            try:
                return bool(self.io.read_input(name))
            except NkioBusyError:
                if retry_index >= self.busy_retry_count:
                    raise
                if self._stop_event.wait(self.busy_retry_delay_s):
                    raise
        raise RuntimeError("unreachable DI busy-retry state")

    def _emit_event(self, event: DiEvent) -> None:
        for callback in list(self._on_change):
            callback(event)
        if event.edge == "rising":
            for callback in list(self._on_rising):
                callback(event)
        elif event.edge == "falling":
            for callback in list(self._on_falling):
                callback(event)

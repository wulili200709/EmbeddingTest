
from __future__ import annotations

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

from PySide6 import QtCore

from common.camera_roles import CAMERA_ROLES, camera_index_for_role, camera_role_for_index
from . import bindings
from . import product_io
from .motion import request_motion_stop, try_motion_trigger
from .workflow import cycle_io, resolve_workflow
from .capture_channels import (
    enabled_single_multi_light_channels,
    is_single_multi_light_mode,
    physical_connected_bindings,
    physical_connected_roles,
    shared_camera_channels,
)
from .capture_policy import (
    DEFAULT_LIGHT_STABLE_MS,
    DEFAULT_RELEASE_PASSWORD,
    RUNTIME_CAPTURE_POLICY_ALL,
    RUNTIME_CAPTURE_POLICY_NG_ONLY,
    delete_capture_artifacts,
    normalize_capture_retention_policy,
    retained_capture_paths_for_policy,
)

_RUN_STATE_ZH_FOR_STATUS = {
    "WaitingTrigger": "等待触发",
    "ReleasedPendingConsume": "已放行，待消耗",
    "CapturingCam1": "采集中（相机1）",
    "CapturingCam2": "采集中（相机2）",
    "CapturingCam3": "采集中（相机3）",
    "CapturingCam4": "采集中（相机4）",
    "Inspecting": "检测中",
    "Aggregating": "汇总结果",
    "CompletedOk": "本轮完成 OK",
    "CompletedNg": "本轮 NG",
    "LockedByNg": "NG 锁定",
    "Error": "运行异常",
    "Unavailable": "服务不可用",
}

from ..algorithm_controller import AlgorithmController
from ..inspection_executor import InspectionExecutionRequest, InspectionExecutor
from ..product_session import ProductSession
from ..runtime_context import RuntimeContextProtocol

from domain import (
    RuntimeInspectionResult,
    aggregate_runtime_outcome,
    build_pending_result,
    recipe_name_from_path,
)
from infrastructure.camera_settings_store import (
    CameraSettingsStore,
    hik_settings_kwargs_from_mapping,
    light_source_mode_from_mapping,
)
from infrastructure.audit_store import RuntimeRecordStore

try:
    from services import (
        CameraInspectionOutcome,
        CsvRecordWriter,
        CsvReleaseLogWriter,
        FinalInspectionOutcome,
        FrameGrabService,
        HikCameraManager,
        HikCameraSettings,
        InspectionRuntime,
        InspectionScheduler,
        PermissionManager,
        ReleaseLogService,
        RunStateMachine,
        TestRecordService,
        frame_to_bgr_image,
    )
except Exception:
    CameraInspectionOutcome = None  # type: ignore[assignment,misc]
    CsvRecordWriter = None          # type: ignore[assignment,misc]
    CsvReleaseLogWriter = None      # type: ignore[assignment,misc]
    FinalInspectionOutcome = None   # type: ignore[assignment,misc]
    FrameGrabService = None         # type: ignore[assignment,misc]
    HikCameraManager = None         # type: ignore[assignment,misc]
    HikCameraSettings = None        # type: ignore[assignment,misc]
    InspectionRuntime = None        # type: ignore[assignment,misc]
    InspectionScheduler = None      # type: ignore[assignment,misc]
    PermissionManager = None        # type: ignore[assignment,misc]
    ReleaseLogService = None        # type: ignore[assignment,misc]
    RunStateMachine = None          # type: ignore[assignment,misc]
    TestRecordService = None        # type: ignore[assignment,misc]
    frame_to_bgr_image = None       # type: ignore[assignment,misc]

try:
    from devices import DiMonitor, IoManager, LightController, TowerLightController
except Exception:
    DiMonitor = None               # type: ignore[assignment,misc]
    IoManager = None               # type: ignore[assignment,misc]
    LightController = None          # type: ignore[assignment,misc]
    TowerLightController = None     # type: ignore[assignment,misc]


DEFAULT_TOWER_LIGHT_OK_FLASH_MS = 200
DEFAULT_TOWER_LIGHT_NG_FLASH_MS = 200
DEFAULT_TOWER_LIGHT_NG_BUZZER_MS = 500
DEFAULT_TOWER_LIGHT_IDLE_BLUE_DELAY_MS = 30000


# ---------------------------------------------------------------------------
# 无硬件时的占位控制器
# ---------------------------------------------------------------------------

class _UiOnlyLightController:
    def __init__(self) -> None:
        self.active_camera: Optional[int] = None
        self._camera_light_modes: Dict[int, str] = {}

    def set_camera_light_mode(self, camera_index: int, mode: str) -> None:
        self._camera_light_modes[int(camera_index)] = str(mode or "board_io").strip() or "board_io"
        if self._camera_light_modes.get(int(camera_index)) != "board_io" and self.active_camera == int(camera_index):
            self.active_camera = None

    def requires_stable_delay(self, camera_index: int) -> bool:
        return self._camera_light_modes.get(int(camera_index), "board_io") == "board_io"

    def prepare_capture(self, camera_index: int) -> None:
        if self.requires_stable_delay(camera_index):
            self.active_camera = int(camera_index)
        else:
            self.active_camera = None

    def finish_capture(self, camera_index: int) -> None:
        if self.active_camera == int(camera_index):
            self.active_camera = None


class _UiOnlyTowerLightController:
    def __init__(self) -> None:
        self.state = "waiting"

    def enter_waiting(self) -> None:
        self.state = "waiting"

    def all_off(self) -> None:
        self.state = "off"

    def enter_inspecting(self, *, positioned: bool = False) -> None:
        self.state = "inspecting"

    def show_ok(self, *, flash_ms=None) -> None:
        self.state = "ok"

    def show_ng(self, *, flash_ms=None, buzzer_ms=None) -> None:
        self.state = "ng"


# ---------------------------------------------------------------------------
# RuntimeController
# ---------------------------------------------------------------------------

def _open_runtime_cameras(runtime, bindings):
    shared = shared_camera_channels(enabled_single_multi_light_channels(runtime))
    settings_by_role = {}
    for role, serial in bindings.items():
        saved = runtime._camera_settings_store.load_for_role(role, serial=serial)
        settings = hik_settings_kwargs_from_mapping(
            saved, default_trigger_mode="software", force_trigger_mode="software",
        )
        if role in shared:
            first = shared[role]
            settings.update(exposure_time_us=first["exposure_time_us"], gain=first["gain"])
        settings_by_role[role] = HikCameraSettings(**settings)
        camera_index = camera_index_for_role(role)
        if camera_index > 0 and hasattr(runtime._light_controller, "set_camera_light_mode"):
            runtime._light_controller.set_camera_light_mode(
                camera_index, light_source_mode_from_mapping(saved),
            )
    service = runtime._frame_grab_service
    service.open_bound_cameras(bindings, settings_by_role=settings_by_role)
    # Arm once without triggering or switching on the light. Capture still
    # belongs to the individual inspection point after its positioning checks.
    for role in shared:
        if role in bindings:
            service.get_device(role).start_grabbing()


class RuntimeController(QtCore.QObject):
    """
    运行链路业务控制器。

    使用方式（MainWindow 中）::

        self.runtime_ctrl = RuntimeController(
            session=self.session,
            algo=self.algo,
            tool_page=self.tool_page,
            import_error=_RUNTIME_IMPORT_ERROR,
            parent=self,
        )
        # 然后在 _connect_signals 里把各 Signal 连到 RuntimeModePage
    """

    # ── 状态类 Signal（逐字段更新，替代原来的整体刷新） ──────────────────
    runtimeStateChanged     = QtCore.Signal(str)   # → runtime_page.set_runtime_state
    productNameChanged      = QtCore.Signal(str)   # → runtime_page.set_current_product
    permissionStatusChanged = QtCore.Signal(str)   # → runtime_page.set_permission_status
    connectionStatusChanged = QtCore.Signal(str)   # → runtime_page.set_connection_status
    towerLightStatusChanged = QtCore.Signal(str)   # → runtime_page.set_tower_light_status
    statusMessageChanged    = QtCore.Signal(str)   # → runtime_page.set_runtime_status
    recordPathChanged       = QtCore.Signal(str)   # → runtime_page.set_record_path
    ioStatusChanged         = QtCore.Signal(bool, str, object)  # (ready, detail, io_controller)

    # ── 动作类 Signal ─────────────────────────────────────────────────────
    camerasEnumerated = QtCore.Signal(list)        # → runtime_page.set_available_cameras
    logAppended       = QtCore.Signal(str)         # → runtime_page.append_log
    busyChanged       = QtCore.Signal(bool)        # → runtime_page.set_busy
    triggerResultReady = QtCore.Signal(str, str)   # (result, detail) → runtime_page.set_final_result
    previewUpdated    = QtCore.Signal(str, object)    # (role, preview source) → MainWindow 转发
    previewCycleStarted = QtCore.Signal(str, str)     # (logical role, trigger id)
    physicalCameraBindingsChanged = QtCore.Signal(dict) # physical role -> serial number
    cameraViewsCleared = QtCore.Signal()           # → runtime_page.clear_camera_views
    activeCameraRolesChanged = QtCore.Signal(list) # → runtime_page.set_active_camera_roles
    physicalCameraRolesChanged = QtCore.Signal(list) # → runtime_page.set_physical_camera_roles
    inspectionItemsChanged = QtCore.Signal(list)   # → runtime_page.set_inspection_items
    cameraResultsChanged = QtCore.Signal(dict)     # → runtime_page.set_camera_results
    durationChanged = QtCore.Signal(int)           # → runtime_page.set_duration_ms
    timingBreakdownChanged = QtCore.Signal(dict)   # → runtime_page.set_timing_breakdown

    # ── 对话框类 Signal（由 MainWindow 弹框） ─────────────────────────────
    warningOccurred = QtCore.Signal(str)           # → QMessageBox.warning
    errorOccurred   = QtCore.Signal(str)           # → QMessageBox.critical
    infoOccurred    = QtCore.Signal(str)           # → QMessageBox.information
    ngBoxSignalChanged = QtCore.Signal(bool)
    motionProgress = QtCore.Signal(object)
    axisInputsChanged = QtCore.Signal()
    _panelStart = QtCore.Signal(object)
    _footSwitchPressed = QtCore.Signal()
    _workflowEdge = QtCore.Signal(object, object)
    productIOChanged = QtCore.Signal(object, str, str, str)
    _ngBoxEvent = QtCore.Signal(object)
    _triggerTaskFinished = QtCore.Signal(object, str)

    def __init__(
        self,
        session: ProductSession,
        algo: AlgorithmController,
        runtime_context: RuntimeContextProtocol,
        import_error: Optional[Exception] = None,
        release_password: str = DEFAULT_RELEASE_PASSWORD,
        lock_on_ng: bool = True,
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._algo = algo
        self._runtime_context = runtime_context
        self._import_error = import_error
        self._release_password = release_password
        from services.machine_io import load_profile
        self.io_profile = load_profile()
        self._axis_panel = None
        self._axis_runtime_workspace = False
        self._panel_cycle = None
        self._manual_motion_active = False
        self._io_test = None
        self._product_io = None
        self._panelStart.connect(self._accept_panel_start, QtCore.Qt.QueuedConnection)
        self._ng_lock_requested = bool(lock_on_ng)
        self._lock_on_ng = self._ng_lock_requested
        self._footSwitchPressed.connect(self.trigger, QtCore.Qt.QueuedConnection)
        self._workflowEdge.connect(self._on_workflow_edge, QtCore.Qt.QueuedConnection)
        self._ngBoxEvent.connect(self._on_ng_box_event, QtCore.Qt.QueuedConnection)

        self._frame_lock = threading.RLock()
        self._inspect_lock = threading.RLock()
        self._trigger_lock = threading.RLock()
        self._axis_stop_requested = threading.Event()
        self._persistence_lock = threading.RLock()
        self._capture_config_lock = threading.RLock()
        self._capture_config_cache_signature: tuple[str, int, int] | None = None
        self._capture_config_cache: dict[str, object] | None = None
        self._trigger_executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="runtime-trigger",
        )
        self._trigger_future: Future | None = None
        self._trigger_description = ""
        self._accept_trigger_jobs = True
        self._triggerTaskFinished.connect(self._on_trigger_task_finished)
        self._persistence_executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="runtime-persist",
        )
        self._persistence_futures: set[Future] = set()
        self._last_capture_paths: Dict[str, str] = {}
        self._last_preview_frames: Dict[str, object] = {}
        self._last_record_path: Optional[str] = None
        self._last_runtime_result: Optional[RuntimeInspectionResult] = None
        self._capture_retention_policy = RUNTIME_CAPTURE_POLICY_ALL
        session_product_dir = Path(str(getattr(self._session, "product_dir", ".") or "."))
        camera_settings_path = str(
            getattr(self._session, "camera_settings_path", session_product_dir / "camera_settings.json")
        )
        self._camera_settings_store = CameraSettingsStore(camera_settings_path)
        self._runtime_results_store = RuntimeRecordStore()
        self._runtime_records_dir = session_product_dir / "runtime_records"
        self._runtime_capture_dir = session_product_dir / "runtime_capture"

        self._camera_manager = None
        self._frame_grab_service = None
        # The station interlock outlives a product selection and a camera connection.
        self._permission_manager = (
            PermissionManager(self._release_password, interlock_store=self._runtime_results_store)
            if PermissionManager is not None else None
        )
        self._scheduler = None
        self._record_service = None
        self._release_log_service = None
        self._runner = None
        self._io_controller = None
        self._io_ready = False
        self._io_status_detail = "IO not initialized"
        self._di_poller = None
        self._inspection_executor = InspectionExecutor(self._runtime_context)
        self._last_item_results_by_camera: Dict[str, list] = {}
        self._light_controller: _UiOnlyLightController = _UiOnlyLightController()
        self._tower_light_controller: _UiOnlyTowerLightController = _UiOnlyTowerLightController()
        self._busy = False
        self._pending_camera_settings_by_serial: Dict[str, dict] = {}
        self._tower_light_settings = {
            "ok_flash_ms": DEFAULT_TOWER_LIGHT_OK_FLASH_MS,
            "ng_flash_ms": DEFAULT_TOWER_LIGHT_NG_FLASH_MS,
            "ng_buzzer_ms": DEFAULT_TOWER_LIGHT_NG_BUZZER_MS,
            "idle_blue_delay_ms": DEFAULT_TOWER_LIGHT_IDLE_BLUE_DELAY_MS,
        }

    def set_capture_retention_policy(self, policy: object) -> None:
        self._capture_retention_policy = normalize_capture_retention_policy(policy)

    def capture_retention_policy(self) -> str:
        return self._capture_retention_policy

    def _submit_persistence_task(
        self,
        callback: Callable[..., Any],
        *args,
        description: str = "",
        **kwargs,
    ) -> Future | None:
        executor = self._persistence_executor
        if executor is None:
            try:
                callback(*args, **kwargs)
            except Exception as exc:
                self.logAppended.emit(
                    f"[runtime] persistence task failed ({description or 'sync-fallback'}): {exc}"
                )
            return None

        try:
            future = executor.submit(callback, *args, **kwargs)
        except RuntimeError:
            try:
                callback(*args, **kwargs)
            except Exception as exc:
                self.logAppended.emit(
                    f"[runtime] persistence task failed ({description or 'sync-fallback'}): {exc}"
                )
            return None

        with self._persistence_lock:
            self._persistence_futures.add(future)

        def _on_done(done: Future) -> None:
            with self._persistence_lock:
                self._persistence_futures.discard(done)
            try:
                done.result()
            except Exception as exc:
                self.logAppended.emit(
                    f"[runtime] persistence task failed ({description or 'async'}): {exc}"
                )

        future.add_done_callback(_on_done)
        return future

    def shutdown_persistence(self, *, wait: bool = True) -> None:
        self.shutdown_trigger_worker(wait=wait)
        with self._persistence_lock:
            executor = self._persistence_executor
            self._persistence_executor = None
        if executor is None:
            return
        executor.shutdown(wait=wait)

    def _submit_trigger_task(
        self,
        callback: Callable[..., Any],
        *args,
        description: str,
    ) -> bool:
        with self._trigger_lock:
            if getattr(self, "_manual_motion_active", False):
                self.statusMessageChanged.emit("双轴手动调试中，请关闭调试窗口后运行检测")
                return False
            executor = self._trigger_executor
            active = self._trigger_future
            if (
                not self._accept_trigger_jobs
                or executor is None
                or (active is not None and not active.done())
                or self._busy
            ):
                self.logAppended.emit(f"[runtime] ignored {description}: inspection already running")
                self.statusMessageChanged.emit("检测正在进行，请等待本轮完成")
                return False
            self._set_busy(True)
            axis_stop = getattr(self, "_axis_stop_requested", None)
            if axis_stop is not None:
                axis_stop.clear()
            try:
                future = executor.submit(callback, *args)
            except Exception as exc:
                self._set_busy(False)
                self.logAppended.emit(f"[runtime] failed to start {description}: {exc}")
                self.errorOccurred.emit(str(exc))
                return False
            self._trigger_future = future
            self._trigger_description = str(description or "trigger task")

        def _on_done(done: Future) -> None:
            self._triggerTaskFinished.emit(done, str(description or "trigger task"))

        future.add_done_callback(_on_done)
        return True

    @QtCore.Slot(object, str)
    def _on_trigger_task_finished(self, done: Future, description: str) -> None:
        self._complete_trigger_task(done, description)

    def _complete_trigger_task(self, done: Future, description: str) -> None:
        with self._trigger_lock:
            if self._trigger_future is not done:
                return
            self._trigger_future = None
            self._trigger_description = ""
        try:
            done.result()
        except Exception as exc:
            self.logAppended.emit(f"[runtime] {description} failed: {exc}")
            self.errorOccurred.emit(str(exc))
        finally:
            # An aborted trigger may never reach the normal result-light call.
            tower = getattr(self, "_tower_light_controller", None)
            if getattr(tower, "state", "") == "inspecting" and self.io_profile == "legacy":
                try:
                    tower.all_off()
                except Exception as exc:
                    self.logAppended.emit(f"[运行] 停止检测指示灯失败：{exc}")
            self._set_busy(False)

    def wait_for_trigger_task(self) -> None:
        with self._trigger_lock:
            future = self._trigger_future
            description = self._trigger_description or "trigger task"
        if future is None:
            return
        try:
            future.result()
        except Exception:
            # The common completion handler below reports the error through Qt signals.
            pass
        self._complete_trigger_task(future, description)

    def shutdown_trigger_worker(self, *, wait: bool = True) -> None:
        product_io.disarm(self)
        request_motion_stop(self)
        with self._trigger_lock:
            self._accept_trigger_jobs = False
            executor = self._trigger_executor
            self._trigger_executor = None
        if executor is not None:
            executor.shutdown(wait=wait)

    def initialize_startup_io(self, *, force: bool = False) -> bool:
        return self._initialize_startup_io(force=force)

    def tower_light_settings(self) -> dict[str, int]:
        return dict(self._tower_light_settings)

    def runtime_records_directory(self) -> str:
        return str(self._runtime_records_dir)

    def update_runtime_records_directory(self, directory: str | Path) -> None:
        target_text = str(directory or "").strip()
        target_dir = Path(target_text) if target_text else Path(self._session.product_dir) / "runtime_records"
        self._runtime_records_dir = target_dir
        self._runtime_records_dir.mkdir(parents=True, exist_ok=True)
        if self._record_service is not None:
            self._record_service.writer.base_directory = self._runtime_records_dir
        self._last_record_path = str(
            self._runtime_records_dir / f"{datetime.now().strftime('%Y-%m-%d')}.csv"
        )
        self.recordPathChanged.emit(self._last_record_path or "-")

    def runtime_capture_directory(self) -> str:
        return str(self._runtime_capture_dir)

    def update_runtime_capture_directory(self, directory: str | Path) -> None:
        target_text = str(directory or "").strip()
        target_dir = Path(target_text) if target_text else Path(self._session.product_dir) / "runtime_capture"
        self._runtime_capture_dir = target_dir
        self._runtime_capture_dir.mkdir(parents=True, exist_ok=True)

    def update_tower_light_settings(self, settings: dict[str, object]) -> None:
        normalized = {
            "ok_flash_ms": max(10, int(settings.get("ok_flash_ms", DEFAULT_TOWER_LIGHT_OK_FLASH_MS))),
            "ng_flash_ms": max(10, int(settings.get("ng_flash_ms", DEFAULT_TOWER_LIGHT_NG_FLASH_MS))),
            "ng_buzzer_ms": max(0, int(settings.get("ng_buzzer_ms", DEFAULT_TOWER_LIGHT_NG_BUZZER_MS))),
            "idle_blue_delay_ms": max(0, int(settings.get("idle_blue_delay_ms", DEFAULT_TOWER_LIGHT_IDLE_BLUE_DELAY_MS))),
        }
        self._tower_light_settings = normalized

        if self._io_controller is None or not getattr(self._io_controller, "is_open", False):
            self._update_status("\u5854\u706f\u65f6\u5e8f\u53c2\u6570\u5df2\u66f4\u65b0")
            return

        tower = self._tower_light_controller
        if TowerLightController is not None and isinstance(tower, TowerLightController) and tower.io is self._io_controller:
            tower.update_timing(
                ok_flash_ms=normalized["ok_flash_ms"],
                ng_flash_ms=normalized["ng_flash_ms"],
                ng_buzzer_ms=normalized["ng_buzzer_ms"],
                idle_blue_delay_s=0 if self.io_profile == "axis" else normalized["idle_blue_delay_ms"] / 1000.0,
            )
            self._update_status("三色灯时序参数已更新")
            return

        previous_state = str(getattr(self._tower_light_controller, "state", "waiting") or "waiting")
        try:
            if hasattr(self._tower_light_controller, "close"):
                self._tower_light_controller.close()
        except Exception:
            pass

        if TowerLightController is None:
            self._tower_light_controller = _UiOnlyTowerLightController()
        else:
            self._tower_light_controller = TowerLightController(
                self._io_controller,
                ok_flash_ms=normalized["ok_flash_ms"],
                ng_flash_ms=normalized["ng_flash_ms"],
                ng_buzzer_ms=normalized["ng_buzzer_ms"],
                blink_while_inspecting=self.io_profile == "legacy",
                idle_blue_delay_s=0 if self.io_profile == "axis" else float(normalized["idle_blue_delay_ms"]) / 1000.0,
            )

        if self._runner is not None:
            try:
                self._runner.tower_light_controller = self._tower_light_controller
            except Exception:
                pass

        if previous_state == "inspecting":
            self._tower_light_controller.enter_inspecting()
        elif previous_state == "off" and hasattr(self._tower_light_controller, "all_off"):
            self._tower_light_controller.all_off()
        elif previous_state == "ok":
            self._tower_light_controller.show_ok()
        elif previous_state in {"ng", "ng_buzzer"}:
            self._tower_light_controller.show_ng()
        elif previous_state == "post_result" and hasattr(self._tower_light_controller, "schedule_idle_waiting"):
            self._tower_light_controller.schedule_idle_waiting()
        else:
            self._tower_light_controller.enter_waiting()

        self._update_status("\u5854\u706f\u65f6\u5e8f\u53c2\u6570\u5df2\u66f4\u65b0")

    def _sync_camera_settings_store_path(self) -> None:
        self._camera_settings_store.set_path(self._session.camera_settings_path)

    # ------------------------------------------------------------------
    # 公开操作方法（RuntimeModePage Signal 直接连到这里）
    # ------------------------------------------------------------------

    def refresh_cameras(self) -> None:
        """枚举可用相机，枚举完成后发射 camerasEnumerated。"""
        if self._import_error is not None:
            self._update_status(f"运行服务不可用：{self._import_error}")
            return

        manager = self._camera_manager
        owns_manager = False
        if manager is None:
            manager = HikCameraManager()
            owns_manager = True

        try:
            infos = manager.enumerate_cameras()
        except Exception as exc:
            self.camerasEnumerated.emit([])
            self.logAppended.emit(f"[相机] 刷新失败：{exc}")
            self._update_status(f"刷新相机失败：{exc}")
            return
        finally:
            if owns_manager:
                try:
                    manager.close()
                except Exception:
                    pass

        descriptions = [
            f"{info.serial_number} / {info.model_name or 'UnknownModel'} / {info.transport_layer}"
            for info in infos
        ]
        self.camerasEnumerated.emit(descriptions)
        self.logAppended.emit(f"[相机] 枚举完成，共 {len(descriptions)} 台")
        self._update_status("已刷新相机列表")

    def connect_cameras(self, bindings_obj) -> None:
        """解析绑定关系并连接相机。"""
        if getattr(self, "_product_io", None) is not None:
            self.statusMessageChanged.emit("请先停止纯 I/O 监听")
            return
        self._sync_camera_settings_store_path()
        raw_bindings = dict(bindings_obj or {})
        bindings = {
            role: str(raw_bindings.get(role, "")).strip()
            for role in CAMERA_ROLES
            if str(raw_bindings.get(role, "")).strip()
        }

        if not bindings:
            self.warningOccurred.emit("请先填写至少一个相机序列号")
            return

        existing_bindings = physical_connected_bindings(self)
        if existing_bindings:
            if existing_bindings == bindings:
                self.warningOccurred.emit("相机已经连接")
                self.logAppended.emit("[camera] connect skipped: requested physical bindings already connected")
                self._update_status("相机已经连接")
                return
            self.logAppended.emit(
                "[camera] reconnect physical bindings: "
                f"old={existing_bindings} new={bindings}"
            )
            self.disconnect(silent=True, close_io=False)

        if not self._rebuild_runner():
            return

        try:
            _open_runtime_cameras(self, bindings)
        except Exception as exc:
            self.disconnect(silent=True, close_io=False)
            self.errorOccurred.emit(f"连接相机失败：{exc}")
            self._update_status(f"连接相机失败：{exc}")
            return

        self._start_di_poller_if_available()

        self.cameraViewsCleared.emit()
        self.logAppended.emit(
            "[相机] 已连接：" + ", ".join(f"{role}={serial}" for role, serial in bindings.items())
        )
        self._update_status("相机已连接，可开始触发")

    def try_connect_cameras(self, bindings_obj) -> bool:
        self._sync_camera_settings_store_path()
        raw_bindings = dict(bindings_obj or {})
        bindings = {
            role: str(raw_bindings.get(role, "")).strip()
            for role in CAMERA_ROLES
            if str(raw_bindings.get(role, "")).strip()
        }

        if not bindings:
            return False

        existing_bindings = physical_connected_bindings(self)
        if existing_bindings:
            if existing_bindings == bindings:
                return True
            self.logAppended.emit(
                "[camera] auto-reconnect physical bindings: "
                f"old={existing_bindings} new={bindings}"
            )
            self.disconnect(silent=True, close_io=False)

        if not self._rebuild_runner():
            return False

        try:
            _open_runtime_cameras(self, bindings)
        except Exception as exc:
            self.disconnect(silent=True, close_io=False)
            self.logAppended.emit(f"[camera] startup auto-connect failed: {exc}")
            self._update_status(f"startup auto-connect failed: {exc}")
            return False

        self._start_di_poller_if_available()
        self.cameraViewsCleared.emit()
        self.logAppended.emit(
            "[camera] startup auto-connect success: "
            + ", ".join(f"{role}={serial}" for role, serial in bindings.items())
        )
        self._update_status("startup auto-connect success")
        return True

    def prepare_product_switch(self) -> None:
        """Stop the old order without tearing down the machine's safety monitor."""
        from .hardware import _stop_inspection_lights

        self.disconnect(silent=True, close_io=False)
        if self._io_test is not None:
            self._io_test.stop_and_wait()
        if self._io_controller is not None and self._io_controller.is_open:
            _stop_inspection_lights(self)

    def disconnect(self, *, silent: bool = False, close_io: bool = True) -> None:
        """断开所有相机并释放运行链路资源。"""
        product_io.disarm(self)
        if getattr(self, "_axis_panel", None):
            self._axis_panel.stop()
        request_motion_stop(self)
        self.wait_for_trigger_task()
        self._stop_di_poller()
        axis_motion = getattr(self, "_axis_motion", None)
        if axis_motion is not None and axis_motion.drives:
            axis_motion.safe_close()
        if close_io:
            self._close_io_controller()
        if self._frame_grab_service is not None:
            try:
                self._frame_grab_service.close_all()
            except Exception:
                pass
        if self._camera_manager is not None:
            try:
                self._camera_manager.close()
            except Exception:
                pass

        self._camera_manager = None
        self._frame_grab_service = None
        self._scheduler = None
        self._record_service = None
        self._release_log_service = None
        self._runner = None
        self._di_poller = None
        self._last_capture_paths = {}
        self._last_preview_frames = {}
        self._last_record_path = None
        self._last_item_results_by_camera = {}
        self._last_runtime_result = self._build_pending_runtime_result(status="PENDING")
        if close_io or self._io_controller is None:
            self._io_controller = None
            self._light_controller = _UiOnlyLightController()
            self._tower_light_controller = _UiOnlyTowerLightController()
        self._busy = False
        self._pending_camera_settings_by_serial = {}

        self.cameraViewsCleared.emit()
        if not silent:
            self.logAppended.emit("[相机] 已断开")
        self._update_status("相机已断开")

    def apply_camera_settings_for_serial(self, serial: str, settings_payload) -> None:
        self._sync_camera_settings_store_path()
        serial_text = str(serial).strip()
        if not serial_text or HikCameraSettings is None:
            return

        payload = dict(settings_payload or {})
        if not payload:
            payload = self._camera_settings_store.load_for_serial(serial_text) or {}
        if not payload:
            return

        matched_roles = self._matching_runtime_roles_by_serial(serial_text)
        if not matched_roles:
            return

        if self._busy:
            self._pending_camera_settings_by_serial[serial_text] = payload
            self.logAppended.emit(f"[camera] queued runtime settings sync for {serial_text}")
            self._update_status(f"camera settings queued: {serial_text}")
            return

        if hasattr(self._light_controller, "set_camera_light_mode"):
            for role in matched_roles:
                camera_index = camera_index_for_role(role)
                if camera_index <= 0:
                    continue
                self._light_controller.set_camera_light_mode(
                    camera_index,
                    light_source_mode_from_mapping(payload),
                )

        try:
            self._apply_camera_settings_now(serial_text, payload, matched_roles=matched_roles)
        except Exception as exc:
            self.errorOccurred.emit(f"Failed to sync runtime camera settings: {exc}")
            self.logAppended.emit(f"[camera] runtime settings sync failed for {serial_text}: {exc}")
            self._update_status(f"camera settings sync failed: {exc}")
            return

        self.logAppended.emit(f"[camera] runtime settings synced for {serial_text}")
        self._update_status(f"camera settings synced: {serial_text}")


    def _reject_pending_ng(self) -> bool:
        if self._permission_manager is None or not self._permission_manager.status().is_locked:
            return False
        reason = "NG 锁定"
        self._write_release_log(event_type="invalid_trigger", result="blocked", message=reason)
        self.triggerResultReady.emit("BLOCKED", reason)
        self._update_status(reason)
        return True

    def set_axis_runtime_workspace(self, active):
        self._axis_runtime_workspace = bool(active)
        if not active:
            product_io.disarm(self)
        if not active and self._axis_panel is not None:
            self._axis_panel.cancel_single_request()

    @QtCore.Slot(object)
    def _accept_panel_start(self, token):
        if self._axis_panel is not None:
            self._axis_panel.accept(token)

    def trigger_camera(self, cam_index: int) -> None:
        if self._product_io is not None or self._pure_io_selected():
            self.statusMessageChanged.emit("纯 I/O 运行期间不触发相机")
            return
        if self.io_profile == "axis":
            from .execution import run_stationary_camera
            panel = self._axis_panel
            role = camera_role_for_index(cam_index)
            if panel is None or not role or self._runner is None:
                self.statusMessageChanged.emit("请先连接双轴 I/O 和运行相机")
                return
            # Match AxisPanel.accept's lock order. Do not enqueue behind a panel start.
            with panel.lock:
                if panel.active or panel.pending is not None or not panel._single_allowed():
                    self.statusMessageChanged.emit("请确认双轴空闲、安全输入就绪且无 NG 锁定")
                    return
                self._submit_trigger_task(
                    run_stationary_camera, self, role, panel, panel.reset_epoch,
                    description=f"{role} 当前位置检测",
                )
            return
        if self.io_profile != "legacy":
            self.statusMessageChanged.emit("请使用设备面板启动双轴检测")
            return
        self._submit_trigger_task(
            self._run_trigger_camera,
            int(cam_index),
            description=f"camera {int(cam_index)} trigger",
        )

    def _run_trigger_camera(self, cam_index: int) -> None:
        """手动触发指定物理序号相机的检测流程（仅该路采图+检测，调试用）。"""
        if self._reject_pending_ng():
            return
        self._sync_camera_settings_store_path()
        self._reload_runtime_context()
        if self._runner is None:
            self.logAppended.emit("[运行] 忽略触发：请先刷新并连接相机")
            self._write_release_log(
                event_type="invalid_trigger",
                result="ignored",
                message="运行链路未初始化",
            )
            self._update_status("尚未建立运行链路")
            return

        release_status_before = (
            self._permission_manager.status()
            if self._permission_manager is not None
            else None
        )
        self._last_capture_paths = {}
        self._last_preview_frames = {}
        self._last_item_results_by_camera = {}
        self._last_runtime_result = self._build_pending_runtime_result(status="RUNNING")
        role_text = f"cam{int(cam_index)}"
        trigger_id = str(getattr(self._last_runtime_result, "task_id", "") or "")
        self.previewCycleStarted.emit(role_text, trigger_id)
        # Clear only the requested canvas so another camera's cached image
        # cannot be mistaken for a fresh capture of this trigger.
        self.previewUpdated.emit(role_text, "")
        self._update_status(f"手动调试：正在触发相机{cam_index}…")
        self.logAppended.emit(f"[运行] 手动触发相机{cam_index}")

        original_precheck = getattr(self._runner, "precheck_callback", None)
        try:
            motion_handled, outcome = try_motion_trigger(self, [role_text])
            if motion_handled:
                pass
            elif is_single_multi_light_mode(self):
                outcome = self._run_single_multi_light_trigger([role_text])
            else:
                self._runner.precheck_callback = lambda: self._precheck_for_roles([role_text])
                outcome = self._runner.on_single_camera_debug_trigger(cam_index)
        except Exception as exc:
            self.logAppended.emit(f"[运行] 触发异常：{exc}")
            self.triggerResultReady.emit("ERROR", str(exc))
            self._last_runtime_result = self._build_pending_runtime_result(status="PENDING")
            self._update_status(f"运行异常：{exc}")
            return
        finally:
            self._runner.precheck_callback = original_precheck

        if outcome is None:
            reason = (
                self._scheduler.can_accept_trigger().reason
                if self._scheduler is not None
                else "当前状态不允许触发"
            )
            self.logAppended.emit(f"[运行] 触发被拒绝：{reason}")
            self._write_release_log(
                event_type="invalid_trigger",
                result="blocked",
                message=reason or "当前状态不允许触发",
            )
            self.triggerResultReady.emit("BLOCKED", reason or "当前状态不允许触发")
            self._last_runtime_result = self._build_pending_runtime_result(status="PENDING")
            self._update_status(reason or "当前状态不允许触发")
            return

        self._finalize_trigger_outcome(
            outcome,
            release_status_before,
            active_roles=[role_text],
        )

    @QtCore.Slot()
    def trigger(self) -> None:
        if self._product_io is not None or self._pure_io_selected():
            self.statusMessageChanged.emit("纯 I/O 流程请在运行界面使用外部输入触发")
            return
        if self.io_profile != "legacy":
            self.statusMessageChanged.emit("请使用设备面板启动双轴检测")
            return
        self._submit_trigger_task(
            self._run_trigger,
            description="foot trigger",
        )

    def _pure_io_selected(self):
        try:
            return product_io.selected(self) is not None
        except (OSError, ValueError) as exc:
            self.logAppended.emit(f"[流程] 无法读取产品流程，{exc}")
            return True

    @QtCore.Slot(object, object)
    def _on_workflow_edge(self, poller, origin):
        if isinstance(poller, product_io.ProductRun):
            if self._product_io is poller:
                panel = self._axis_panel
                if panel:
                    with panel.lock:
                        poller.accept(origin)
                else:
                    poller.accept(origin)
            return
        if (self.io_profile != "legacy" or self._di_poller is not poller
                or getattr(self, "_manual_motion_active", False)):
            return
        if origin[1] is None:
            from services.inspection_workflow import active_source
            try:
                if origin[0] == Path(self._session.product_dir) and active_source(origin[0]) is None:
                    self.trigger()
            except (OSError, ValueError) as exc:
                self.logAppended.emit(f"[流程] 触发已忽略，{exc}")
            return
        self._submit_trigger_task(self._run_trigger, origin, description=f"DI {origin[2]}")

    def _run_trigger(self, origin=None):
        """执行脚踏触发检测流程。"""
        if self._reject_pending_ng():
            return
        self._sync_camera_settings_store_path()
        self._reload_runtime_context()
        if self._runner is None:
            self.logAppended.emit("[运行] 忽略触发：请先刷新并连接相机")
            self._write_release_log(
                event_type="invalid_trigger",
                result="ignored",
                message="运行链路未初始化",
            )
            self._update_status("尚未建立运行链路")
            return

        release_status_before = (
            self._permission_manager.status()
            if self._permission_manager is not None
            else None
        )
        self._last_capture_paths = {}
        self._last_preview_frames = {}
        self._last_item_results_by_camera = {}
        self._last_runtime_result = self._build_pending_runtime_result(status="RUNNING")
        required_roles = self._required_roles()
        trigger_id = str(getattr(self._last_runtime_result, "task_id", "") or "")
        for role in required_roles:
            self.previewCycleStarted.emit(role, trigger_id)
        axis_mode = getattr(self, "io_profile", "legacy") == "axis"
        self._update_status("开始执行双轴检测" if axis_mode else
                            f"开始检测，触发信号 {origin[2]}" if origin else "开始执行脚踏触发链路")

        finalized = False
        try:
            workflow, required_roles = resolve_workflow(self, required_roles, origin)
            options = {"workflow": workflow} if workflow else {}
            sequence = cycle_io(self, workflow, origin)
            if sequence:
                options["sequence"] = sequence
            if workflow:
                self.logAppended.emit(f"[流程] {workflow.name}  {' → '.join(required_roles)}")
            try:
                motion_handled, outcome = try_motion_trigger(self, required_roles, **options)
                if not motion_handled:
                    if is_single_multi_light_mode(self):
                        outcome = self._run_single_multi_light_trigger(required_roles, **options)
                    else:
                        outcome = self._runner.on_roles_trigger(required_roles, **options)
                if sequence and outcome and not outcome.error_message and outcome.final_result in ("OK", "NG"):
                    finalized = True
                    self._finalize_trigger_outcome(outcome, release_status_before, active_roles=required_roles)
                    sequence.after_record(workflow, outcome.final_result == "OK", self._tower_light_controller)
            finally:
                if sequence:
                    sequence.close()
        except Exception as exc:
            if finalized:
                self._scheduler.on_error(lock_as_ng=True)
                self._tower_light_controller.show_ng()
                exc = RuntimeError(f"检测结果 {outcome.final_result}，记录或后续 I/O 异常，{exc}")
            self.logAppended.emit(f"[运行] 触发异常：{exc}")
            self.triggerResultReady.emit("ERROR", str(exc))
            if not finalized:
                self._last_runtime_result = self._build_pending_runtime_result(status="PENDING")
            self._update_status(f"运行异常：{exc}")
            return
        if outcome is None:
            reason = (
                self._scheduler.can_accept_trigger().reason
                if self._scheduler is not None
                else "当前状态不允许触发"
            )
            self.logAppended.emit(f"[运行] 触发被拒绝：{reason}")
            self._write_release_log(
                event_type="invalid_trigger",
                result="blocked",
                message=reason or "当前状态不允许触发",
            )
            self.triggerResultReady.emit("BLOCKED", reason or "当前状态不允许触发")
            self._last_runtime_result = self._build_pending_runtime_result(status="PENDING")
            self._update_status(reason or "当前状态不允许触发")
            return

        if not finalized:
            self._finalize_trigger_outcome(
                outcome,
                release_status_before,
                active_roles=required_roles,
            )
        return outcome

    @property
    def ng_box_input(self) -> str:
        if self._io_controller is not None:
            mapping = self._io_controller.mapping
            if "ng_box" in mapping.di_names():
                return " 或 ".join(f"DI{ch}" for ch in mapping.get_input("ng_box").channels)
            return ""
        return "DI1" if self.io_profile == "axis" else "DI2"

    def ng_box_prompt(self) -> str:
        input_name = self.ng_box_input
        if not input_name:
            return "本机未配置 NG 盒输入，请核对接线配置"
        return f"请将 NG 产品放入 NG 盒，等待 {input_name} 入盒信号解锁"

    @QtCore.Slot(object)
    def _on_ng_box_event(self, event) -> None:
        if self.io_profile == "axis" and (self._axis_panel is None or not self._axis_panel.armed):
            return
        self.ngBoxSignalChanged.emit(bool(event.state))
        if event.edge != "rising" or self._scheduler is None:
            return
        if self._scheduler.release_from_ng_box(event.timestamp):
            self.logAppended.emit(f"[NG盒] {self.ng_box_input} 入盒信号有效，已自动解锁")
            self._write_release_log(event_type="ng_box_release", result="granted",
                                    message=f"{self.ng_box_input} 确认 NG 产品入盒，自动解锁")
            self._update_status("NG 产品已入盒，等待下一次检测")
        elif self._permission_manager.storage_error:
            self._update_status()

    def requires_ng_box_confirmation(self) -> bool:
        return self._lock_on_ng or (
            self._permission_manager is not None and self._permission_manager.is_locked
        )

    def release(self, password: str) -> None:
        if self.requires_ng_box_confirmation():
            self.infoOccurred.emit(self.ng_box_prompt())
            return
        """尝试放行 NG 锁定。"""
        if self._scheduler is None or self._permission_manager is None:
            self.infoOccurred.emit("请先连接相机并初始化运行链路")
            self._write_release_log(
                event_type="release_request",
                result="ignored",
                message="运行链路未初始化",
            )
            self._update_status("运行链路未初始化")
            return

        if not self._permission_manager.is_locked:
            self.logAppended.emit("[放行] 当前未锁定，无需放行")
            self._write_release_log(
                event_type="release_request",
                result="ignored",
                message="当前未锁定，无需放行",
            )
            self._update_status("当前未锁定，无需放行")
            return

        if self._scheduler.try_release_ng_lock(password):
            self.logAppended.emit("[放行] 密码正确，已放行一次，等待下一次有效检测消耗")
            self._write_release_log(
                event_type="release_request",
                result="granted",
                message="密码正确，已放行一次",
            )
            self._update_status("已放行一次，等待下一次有效检测")
            return

        self.logAppended.emit("[放行] 密码错误")
        self._write_release_log(
            event_type="release_request",
            result="rejected",
            message="密码错误",
        )
        self._update_status("放行失败：密码错误")

    def update_release_password(self, password: str) -> None:
        password_text = str(password).strip()
        if not password_text:
            return
        self._release_password = password_text
        if self._permission_manager is not None:
            self._permission_manager.update_password(password_text)
        self.logAppended.emit("[放行] 放行密码已更新")
        self._update_status("放行密码已更新")

    def refresh_all_status(self, message: Optional[str] = None) -> None:
        """
        主动推送所有状态 Signal（产品切换 / 会话清空后 MainWindow 调用）。
        """
        self._sync_camera_settings_store_path()
        self._reload_runtime_context()
        self._update_status(message)

    def connected_roles(self) -> list[str]:
        return self._connected_roles()

    def connected_physical_roles(self) -> list[str]:
        return physical_connected_roles(self)

    def connected_physical_bindings(self) -> dict[str, str]:
        return physical_connected_bindings(self)

    # ------------------------------------------------------------------
    # 内部：构建运行链路
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # 内部：检测回调
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # 内部：统一状态推送（替代原 _refresh_runtime_status_ui）
    # ------------------------------------------------------------------

bindings.bind_runtime_controller(RuntimeController)

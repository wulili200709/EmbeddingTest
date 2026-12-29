"""Replay a snapshot of one camera's test list without a machine controller."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from algorithms.image_io import imread
from application import AlgorithmController, InspectionExecutionRequest, InspectionExecutor, ProductRuntimeContext
from application.runtime.preview_frame import build_runtime_preview_frame
from services import lens_correction
from ui.debug.tool_page.lens_correction_flow import sample_source
from ui.i18n import tr
from ui.window_common import update_runtime_preview
from .runtime_mode_pyside6 import RuntimeModePage


class ReplayInspector:
    """Keep models in one worker for the batch. Never read a sample's ROI JSON."""

    def __init__(self, session, role):
        self.session = copy(session)
        self.role = role
        self.executor = None

    def inspect(self, path):
        role, folder = self.role, self.session.product_dir
        source = sample_source(self, path, role)
        if not Path(source).is_file():
            raise FileNotFoundError(source)
        if not lens_correction.get_config(folder, role).enabled:
            lens_correction.validate_prepared_path(source, folder, role)
        image = imread(source)
        if image is None:
            raise FileNotFoundError(source)
        correction = lens_correction.prepare_array(image, folder, role, source_path=source)
        frame = build_runtime_preview_frame(
            role=role, image_bgr=correction.image, product_dir=folder, camera_role=role,
            correction_profile_id=correction.profile_id if correction.corrected else "",
        )
        try:
            if self.executor is None:
                context = ProductRuntimeContext(self.session, AlgorithmController(), persist_synced_items=False)
                self.items = [item for item in context.inspection_items if item.camera_id == role]
                if not any(item.enabled for item in self.items):
                    raise RuntimeError(tr("debug.enable_one_tool", role=role))
                self.executor = InspectionExecutor(context)
            result = self.executor.execute(InspectionExecutionRequest(
                camera_id=role, items=self.items, image_bgr=correction.image,
                image_prepared=True, correction_ms=correction.correction_ms,
            ))
            frame.roi_shapes = tuple(result.roi_shapes)
            frame.measurements = tuple(result.measurements)
            return frame, result, ""
        except Exception as exc:
            # Still show the current image if localization or inference fails.
            return frame, None, str(exc) or type(exc).__name__


class SampleReplayDialog(QtWidgets.QDialog):
    def __init__(self, parent, inspector, paths):
        super().__init__(parent)
        self.inspector = inspector
        self.paths = tuple(paths)
        role = inspector.role
        self.setWindowTitle(tr("runtime.replay_title", product=inspector.session.current_product, role=role))
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint)
        self.resize(1120, 720)
        self.setStyleSheet(
            "QDialog{background:#292929;} QLabel{color:#eee;}"
            "QPushButton,QComboBox{background:#424242;color:#eee;border:1px solid #666;"
            "padding:5px 10px;border-radius:3px;} QPushButton:hover{background:#555;}"
            "QPushButton:disabled,QComboBox:disabled{color:#999;}"
        )
        layout = QtWidgets.QVBoxLayout(self)
        toolbar = QtWidgets.QHBoxLayout()
        layout.addLayout(toolbar)
        info = QtWidgets.QLabel(tr("runtime.replay_info", role=role.upper()))
        info.setStyleSheet("color:#ffcb64;font-weight:bold;")
        toolbar.addWidget(info)
        self.listing = QtWidgets.QComboBox()
        self.listing.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.listing.setMinimumContentsLength(12)
        toolbar.addWidget(self.listing, 1)
        self.previous = QtWidgets.QPushButton(tr("runtime.replay_previous"))
        self.play = QtWidgets.QPushButton()
        self.next = QtWidgets.QPushButton(tr("runtime.replay_next"))
        for button in (self.previous, self.play, self.next):
            button.setAutoDefault(False)
            toolbar.addWidget(button)
        self.errors = QtWidgets.QLabel()
        toolbar.addWidget(self.errors)

        self.page = RuntimeModePage()
        self.page.configure_replay(role)
        layout.addWidget(self.page, 1)
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(QtCore.Qt.PlainText)
        self.message.setStyleSheet("color:#ffab91;")
        self.message.hide()
        layout.addWidget(self.message)
        self.results = {}
        for i in range(len(self.paths)):
            self.listing.addItem(self._label(i))
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sample-replay")
        self.future = None
        self.index = -1
        self.playing = True
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._advance)
        self.poll = QtCore.QTimer(self)
        self.poll.timeout.connect(self._completed)
        self.previous.clicked.connect(lambda: self._select(self.index - 1))
        self.next.clicked.connect(lambda: self._select(self.index + 1))
        self.listing.activated.connect(self._select)
        self.play.clicked.connect(self._toggle)
        self.finished.connect(self._shutdown)
        self._advance()

    def _label(self, i):
        result = self.results.get(i, "")
        return f"{i+1}/{len(self.paths)}   {Path(self.paths[i]).name}   {result}"

    def _controls(self):
        ready = self.future is None
        last = self.index == len(self.paths) - 1
        self.previous.setEnabled(ready and self.index > 0)
        self.next.setEnabled(ready and not last)
        self.listing.setEnabled(ready)
        action = "pause" if self.playing else "restart" if last else "resume"
        self.play.setText(tr("runtime.replay_" + action))
        counts = list(self.results.values())
        self.errors.setText(tr("runtime.replay_error", count=counts.count("ERROR")))
        self.page.set_replay_counts(counts.count("OK"), counts.count("NG"))

    def _toggle(self):
        self.playing = not self.playing
        self.timer.stop()
        if self.playing and self.future is None:
            if self.index == len(self.paths) - 1:
                self.index = -1
                self.results.clear()
                for i in range(len(self.paths)):
                    self.listing.setItemText(i, self._label(i))
            self._advance()
        else:
            self._controls()

    def _select(self, index):
        if self.future is None and 0 <= index < len(self.paths):
            self.timer.stop()
            self.playing = False
            self._inspect(index)

    def _advance(self):
        if self.playing and self.future is None:
            self._inspect(self.index + 1)

    def _inspect(self, index):
        self.index = index
        self.listing.setCurrentIndex(index)
        self.message.hide()
        self.page.set_timing_breakdown({})
        self.page.set_inspection_items([])
        self.page.set_camera_preview_source(self.inspector.role, None)
        self.page.set_camera_pixmap(self.inspector.role, None, placeholder=tr("runtime.inspecting"))
        self.page.set_final_result("INSPECTING", "")
        self.future = self.pool.submit(self.inspector.inspect, self.paths[index])
        self._controls()
        self.poll.start(30)

    def _completed(self):
        if not self.future.done():
            return
        self.poll.stop()
        role = self.inspector.role
        try:
            frame, result, error = self.future.result()
        except Exception as exc:
            frame, result, error = None, None, str(exc) or type(exc).__name__
        self.future = None
        status = result.result if result else "ERROR"
        if result:
            self.page.set_inspection_items([item.to_runtime_row() for item in result.item_results])
            self.page.set_camera_results({role: status})
            self.page.set_timing_breakdown({
                f"{role}_match_ms": result.match_ms, f"{role}_infer_ms": result.infer_ms,
                f"{role}_total_ms": result.total_ms, "duration_ms": result.total_ms,
                f"{role}_correction_ms": (result.raw_row or {}).get("timing_breakdown", {}).get("correction_ms", 0),
            })
        else:
            self.message.setText(error)
            self.message.show()
            if frame is None:
                self.page.set_camera_pixmap(role, None, placeholder="ERROR")
        self.page.set_final_result(status, result.detail if result else error)
        if frame is not None:
            update_runtime_preview(self.page, role, frame)
        self.results[self.index] = status
        self.listing.setItemText(self.index, self._label(self.index))
        if self.index == len(self.paths) - 1:
            self.playing = False
        self._controls()
        if self.playing:
            self.timer.start(900)

    def _shutdown(self):
        self.timer.stop()
        self.poll.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)


def replay_test_samples(parent, tool_page):
    role = tool_page._selected_image_list_camera_role()
    paths = tool_page._sample_paths_for_kind("test", role)
    if not paths:
        QtWidgets.QMessageBox.information(parent, tr("runtime.replay_samples"),
                                          tr("runtime.replay_empty", role=role.upper()))
        return
    dialog = SampleReplayDialog(parent, ReplayInspector(tool_page.session, role), paths)
    dialog.exec()
    dialog.deleteLater()

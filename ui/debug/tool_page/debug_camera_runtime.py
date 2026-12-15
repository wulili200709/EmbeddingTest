from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtCore, QtGui

try:
    from services import (
        FrameGrabService,
        HikCameraManager,
        HikCameraSettings,
        HikFrame,
        frame_to_rgb_image,
    )
except Exception:
    FrameGrabService = None  # type: ignore[assignment]
    HikCameraManager = None  # type: ignore[assignment]
    HikCameraSettings = None  # type: ignore[assignment]
    HikFrame = None  # type: ignore[assignment]
    frame_to_rgb_image = None  # type: ignore[assignment]


def qimage_from_hik_frame(frame: "HikFrame") -> QtGui.QImage:
    if frame_to_rgb_image is None:
        raise RuntimeError("camera frame conversion service is unavailable")
    return qimage_from_rgb_image(frame_to_rgb_image(frame))


def qimage_from_rgb_image(image: np.ndarray) -> QtGui.QImage:
    if image.ndim == 2:
        height, width = image.shape
        return QtGui.QImage(
            image.data,
            width,
            height,
            image.strides[0],
            QtGui.QImage.Format.Format_Grayscale8,
        ).copy()

    if image.ndim == 3 and image.shape[2] >= 3:
        rgb = np.ascontiguousarray(image[:, :, :3])
        height, width, _ = rgb.shape
        return QtGui.QImage(
            rgb.data,
            width,
            height,
            rgb.strides[0],
            QtGui.QImage.Format.Format_RGB888,
        ).copy()

    raise ValueError("unsupported frame shape for debug preview")


MAX_PENDING_SAVES = 4  # About 60 MB of RGB frames at 2448 × 2048.


def _save_png(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("同名文件已存在")
    pixels = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise OSError("PNG 编码失败")
    output = QtCore.QSaveFile(str(path))
    if not output.open(QtCore.QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())
    if output.write(encoded.tobytes()) != encoded.nbytes:
        output.cancelWriting()
        raise OSError("PNG 写入失败")
    if not output.commit():
        raise OSError(output.errorString())


class CameraPreviewService:
    """A single serial camera queue and a separate PNG writer for both preview windows."""

    def __init__(self):
        self.camera = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview-camera")
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview-png")

    def connect(self, camera, store, role, serial, **options):
        from application.runtime.manual_preview import connect_preview_camera
        return self.camera.submit(connect_preview_camera, camera, store, role, serial, **options)

    def frame(self, grab, *, role="", directory=None):
        return self.camera.submit(self._frame, grab, role, directory)

    def _frame(self, grab, role, directory):
        pixels = frame_to_rgb_image(grab())
        image = qimage_from_rgb_image(pixels)
        if directory is None:
            return image, None, None
        path = Path(directory) / f"{role}_debug_cam_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
        return image, path, self.writer.submit(_save_png, pixels, path)

    @staticmethod
    def finish_save(page, save, path, *, training=True):
        """Only the GUI thread updates the product list, after atomic commit."""
        try:
            save.result()
        except Exception as exc:
            state = "取图成功，保存失败"
            return None, state, f"{state} · {path} · {exc}"
        kind = "训练样本" if training else "测试样本"
        try:
            role = page.sample_list_controller.add_capture(path, training=training)
        except Exception as exc:
            state = f"原图已保存，未加入{kind}"
            return None, state, f"{state} · {path} · {exc}"
        state = f"单次取图已保存，已加入 {role} {kind}"
        return role, state, f"{state} · {path}"

    def shutdown(self):
        self.camera.shutdown(wait=True)
        self.writer.shutdown(wait=True)


def preview_service(page):
    service = vars(page).get("_camera_preview_service")
    if service is None:
        service = page._camera_preview_service = CameraPreviewService()
    return service

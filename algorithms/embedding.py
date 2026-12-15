from __future__ import annotations

import glob
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import models, transforms

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

try:
    import onnx  # type: ignore  # noqa: F401
except Exception:  # pragma: no cover
    onnx = None

try:
    import onnxruntime as ort  # type: ignore
except Exception:  # pragma: no cover
    ort = None

from common.app_paths import writable_embedding_test_root
from common.algorithm_codes import learning_backbone_storage_code, storage_code_backbone
from common.labelme_io import (
    clamp_roi_xywh,
    labelme_json_of_image,
)

from .embedding_core import compute_prototypes, predict_one, score_topk


_BACKBONE_OUTPUT_CHANNELS = {
    "efficientnet_b0": 1280,
    "mobilenet_v3_small": 576,
    "mobilenet_v3_large": 960,
}


def _is_lite_runtime() -> bool:
    return str(os.environ.get("LC_SYSTEM_LITE", "")).strip().lower() in {"1", "true", "yes", "lite"}


_ORT_EXPORT_VERSION = "opset12_v1" if _is_lite_runtime() else "v1"
_ORT_EXPORT_LOCK = RLock()
_EMBEDDING_CACHE_VERSION = "v1"
_DEFAULT_CPU_INFERENCE_CHUNK_SIZE = 2
_MAX_CPU_INFERENCE_CHUNK_SIZE = 256
_DEFAULT_CPU_INFERENCE_THREADS = 0


def _normalize_cpu_inference_chunk_size(value: object) -> int:
    try:
        chunk_size = int(value)
    except (TypeError, ValueError):
        chunk_size = _DEFAULT_CPU_INFERENCE_CHUNK_SIZE
    return max(1, min(_MAX_CPU_INFERENCE_CHUNK_SIZE, chunk_size))


def _configured_cpu_inference_chunk_size() -> int:
    environment_value = str(os.environ.get("LC_CPU_INFERENCE_CHUNK_SIZE", "")).strip()
    if environment_value:
        return _normalize_cpu_inference_chunk_size(environment_value)
    settings_path = writable_embedding_test_root(__file__) / "config" / "runtime_mode_settings.json"
    try:
        with open(settings_path, "r", encoding="utf-8") as handle:
            settings = json.load(handle)
        if isinstance(settings, dict):
            return _normalize_cpu_inference_chunk_size(
                settings.get("cpu_inference_chunk_size", _DEFAULT_CPU_INFERENCE_CHUNK_SIZE)
            )
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        pass
    return _DEFAULT_CPU_INFERENCE_CHUNK_SIZE


def _configured_cpu_inference_threads() -> int:
    value = str(os.environ.get("LC_CPU_INFERENCE_THREADS", "")).strip()
    if not value:
        settings_path = writable_embedding_test_root(__file__) / "config" / "runtime_mode_settings.json"
        try:
            with settings_path.open("r", encoding="utf-8") as handle:
                value = json.load(handle).get("cpu_inference_threads", _DEFAULT_CPU_INFERENCE_THREADS)
        except (OSError, TypeError, ValueError, AttributeError):
            value = _DEFAULT_CPU_INFERENCE_THREADS
    try:
        return max(0, min(64, int(value)))
    except (TypeError, ValueError):
        return _DEFAULT_CPU_INFERENCE_THREADS


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class _NormalizedEmbeddingBackbone(torch.nn.Module):
    def __init__(self, feature_extractor: torch.nn.Module) -> None:
        super().__init__()
        self.feature_extractor = feature_extractor

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        feat = self.feature_extractor(batch)
        feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        feat = F.normalize(feat, dim=1)
        return feat


@dataclass(frozen=True)
class OrtBackboneRunner:
    session: Any
    input_name: str
    output_name: str
    input_shape: Tuple[object, ...]
    providers: Tuple[str, ...]
    device: str
    model_path: str
    model_format: str = "ort"
    runtime_backend: str = "ort"
    cpu_inference_chunk_size: int = _DEFAULT_CPU_INFERENCE_CHUNK_SIZE
    cpu_inference_threads: int = _DEFAULT_CPU_INFERENCE_THREADS

    def run(
        self,
        batch: object,
        *,
        timing_breakdown: Optional[dict[str, object]] = None,
    ) -> np.ndarray:
        if isinstance(batch, torch.Tensor):
            batch_np = batch.detach().cpu().numpy()
        else:
            batch_np = np.asarray(batch, dtype=np.float32)
        batch_np = np.ascontiguousarray(batch_np.astype(np.float32, copy=False))
        batch_size = int(batch_np.shape[0]) if batch_np.ndim >= 1 else 0
        fixed_batch = self._fixed_batch_size()
        chunk_size = max(1, batch_size)
        chunk_count = 1 if batch_size else 0
        if fixed_batch == 1 and batch_size > 1:
            chunk_size = 1
            chunk_count = batch_size
            outputs = [
                self._run_session(batch_np[index : index + 1])
                for index in range(batch_size)
            ]
            result = np.concatenate(outputs, axis=0)
        elif self._uses_cpu_execution_provider() and batch_size > 0:
            configured_chunk_size = _normalize_cpu_inference_chunk_size(
                self.cpu_inference_chunk_size
            )
            chunk_size = min(configured_chunk_size, batch_size)
            chunk_count = (batch_size + chunk_size - 1) // chunk_size
            if chunk_count > 1:
                outputs = [
                    self._run_session(batch_np[index : index + chunk_size])
                    for index in range(0, batch_size, chunk_size)
                ]
                result = np.concatenate(outputs, axis=0)
            else:
                result = self._run_session(batch_np)
        else:
            result = self._run_session(batch_np)
        if timing_breakdown is not None:
            timing_breakdown.update(
                {
                    "backbone_backend": "ort",
                    "backbone_provider": self._primary_provider(),
                    "backbone_batch_size": batch_size,
                    "backbone_chunk_size": chunk_size,
                    "backbone_chunk_count": chunk_count,
                }
            )
        return result

    def _primary_provider(self) -> str:
        return str(self.providers[0]).strip() if self.providers else ""

    def _uses_cpu_execution_provider(self) -> bool:
        return (
            _device_kind(self.device) == "cpu"
            and self._primary_provider() == "CPUExecutionProvider"
        )

    def _fixed_batch_size(self) -> Optional[int]:
        if not self.input_shape:
            return None
        first_dim = self.input_shape[0]
        if isinstance(first_dim, (int, np.integer)) and int(first_dim) > 0:
            return int(first_dim)
        return None

    def _run_session(self, batch_np: np.ndarray) -> np.ndarray:
        outputs = self.session.run([self.output_name], {self.input_name: batch_np})
        return np.asarray(outputs[0], dtype=np.float32)


def _build_torch_backbone_model(name: str) -> tuple[torch.nn.Module, int]:
    name = storage_code_backbone(name)
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        feat = model.features
        out_ch = 1280
    elif name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        feat = model.features
        out_ch = 576
    elif name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        feat = model.features
        out_ch = 960
    else:
        raise ValueError(f"Unknown backbone: {name}")

    wrapper = _NormalizedEmbeddingBackbone(feat)
    wrapper.eval()
    setattr(wrapper, "runtime_backend", "torch")
    return wrapper, out_ch


def _normalized_device(device: Optional[str] = None) -> str:
    normalized = str(device or get_device()).strip()
    return normalized or "cpu"


def _device_kind(device: Optional[str] = None) -> str:
    normalized = _normalized_device(device).lower()
    return "cuda" if normalized.startswith("cuda") else "cpu"


def _normalized_backbone_backend(preferred_backend: Optional[str] = None) -> str:
    normalized = str(preferred_backend or "auto").strip().lower() or "auto"
    if normalized not in {"auto", "ort", "torch"}:
        raise ValueError(f"unsupported backbone backend: {preferred_backend}")
    return normalized


def _ort_cache_root() -> Path:
    return writable_embedding_test_root(__file__) / ".cache" / "ort_backbones"


def _backbone_onnx_path(name: str) -> Path:
    return _ort_cache_root() / f"{learning_backbone_storage_code(name)}_{_ORT_EXPORT_VERSION}.onnx"


def _backbone_ort_path(name: str, *, device: str) -> Path:
    return _ort_cache_root() / f"{learning_backbone_storage_code(name)}_{_device_kind(device)}_{_ORT_EXPORT_VERSION}.ort"


def _ort_providers_for_device(device: Optional[str] = None) -> tuple[str, ...]:
    if ort is None:
        return ()
    try:
        available = set(ort.get_available_providers())
    except Exception:
        return ()
    if _device_kind(device) == "cuda":
        if "CUDAExecutionProvider" in available:
            return ("CUDAExecutionProvider", "CPUExecutionProvider")
        return ()
    if "CPUExecutionProvider" in available:
        return ("CPUExecutionProvider",)
    return ()


def _export_backbone_onnx(name: str, onnx_path: Path) -> None:
    name = storage_code_backbone(name)
    if onnx is None:
        raise RuntimeError("onnx is required to export ORT backbone models")
    model, _ = _build_torch_backbone_model(name)
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    os.makedirs(onnx_path.parent, exist_ok=True)
    if not _is_lite_runtime():
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            export_params=True,
            do_constant_folding=True,
            verbose=False,
            input_names=["input"],
            output_names=["embedding"],
            dynamo=False,
            report=False,
            verify=False,
            profile=False,
            dynamic_axes={
                "input": {0: "batch_size"},
                "embedding": {0: "batch_size"},
            },
            opset_version=17,
        )
        return

    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["embedding"],
        dynamo=False,
    )


def export_backbone_onnx(backbone: str, *, device: Optional[str] = None) -> dict[str, object]:
    normalized_name = storage_code_backbone(backbone)
    normalized_device = _normalized_device(device)
    runtime_path = _ensure_ort_model(normalized_name, device=normalized_device)
    onnx_path = _backbone_onnx_path(normalized_name)
    input_shape: list[int | str] = []
    opsets: list[tuple[str, int]] = []
    if onnx is not None and onnx_path.exists():
        model = onnx.load(str(onnx_path))
        if model.graph.input:
            for dim in model.graph.input[0].type.tensor_type.shape.dim:
                input_shape.append(int(dim.dim_value) if dim.dim_value else str(dim.dim_param or "?"))
        for item in model.opset_import:
            opsets.append((str(item.domain or "ai.onnx"), int(item.version)))
    return {
        "backbone": normalized_name,
        "onnx_path": str(onnx_path),
        "runtime_path": str(runtime_path),
        "input_shape": input_shape,
        "opsets": opsets,
    }


def _ensure_ort_model(name: str, *, device: str) -> Path:
    name = storage_code_backbone(name)
    ort_path = _backbone_ort_path(name, device=device)
    if ort_path.exists():
        return ort_path

    onnx_path = _backbone_onnx_path(name)
    with _ORT_EXPORT_LOCK:
        if ort_path.exists():
            return ort_path
        if not onnx_path.exists():
            _export_backbone_onnx(name, onnx_path)
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        can_save_ort = False
        try:
            session_options.optimized_model_filepath = str(ort_path)
            session_options.add_session_config_entry("session.save_model_format", "ORT")
            can_save_ort = True
        except Exception:
            can_save_ort = False
        if not can_save_ort:
            return onnx_path
        ort.InferenceSession(
            str(onnx_path),
            sess_options=session_options,
            providers=list(_ort_providers_for_device(device)),
        )
    if ort_path.exists():
        return ort_path
    return onnx_path


def _load_ort_backbone(name: str, *, device: str) -> Optional[OrtBackboneRunner]:
    name = storage_code_backbone(name)
    if ort is None:
        return None
    providers = _ort_providers_for_device(device)
    if not providers:
        return None
    cpu_threads = _configured_cpu_inference_threads() if _device_kind(device) == "cpu" else 0
    session_kwargs = {"providers": list(providers)}
    if _device_kind(device) == "cpu":
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = cpu_threads
        session_options.inter_op_num_threads = 1
        # Yield CPU workers between batches so they do not compete with the
        # camera/image preprocessing or other camera sessions while idle.
        session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session_kwargs["sess_options"] = session_options
    try:
        model_path = _ensure_ort_model(name, device=device)
        try:
            session = ort.InferenceSession(str(model_path), **session_kwargs)
        except Exception:
            if str(model_path).lower().endswith(".ort"):
                try:
                    os.remove(model_path)
                except OSError:
                    pass
                model_path = _ensure_ort_model(name, device=device)
                session = ort.InferenceSession(str(model_path), **session_kwargs)
            else:
                raise
    except Exception:
        return None
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if not inputs or not outputs:
        return None
    return OrtBackboneRunner(
        session=session,
        input_name=str(inputs[0].name),
        output_name=str(outputs[0].name),
        input_shape=tuple(getattr(inputs[0], "shape", ()) or ()),
        providers=tuple(str(provider) for provider in providers),
        device=device,
        model_path=str(model_path),
        model_format=model_path.suffix.lstrip(".") or "ort",
        cpu_inference_chunk_size=_configured_cpu_inference_chunk_size(),
        cpu_inference_threads=cpu_threads,
    )


def describe_backbone_runner(feat_net: object) -> dict[str, object]:
    backend = str(getattr(feat_net, "runtime_backend", "") or "torch").strip().lower() or "torch"
    model_format = str(getattr(feat_net, "model_format", "") or "").strip().lower()
    if not model_format and backend == "torch":
        model_format = "torch"
    model_path = str(getattr(feat_net, "model_path", "") or "").strip()
    providers = tuple(
        str(provider).strip()
        for provider in tuple(getattr(feat_net, "providers", ()) or ())
        if str(provider).strip()
    )
    return {
        "backend": backend,
        "model_format": model_format,
        "model_path": model_path,
        "providers": providers,
        "cpu_inference_chunk_size": int(
            getattr(feat_net, "cpu_inference_chunk_size", 0) or 0
        ),
        "cpu_inference_threads": int(getattr(feat_net, "cpu_inference_threads", 0) or 0),
    }


def load_backbone(
    name: str,
    device: Optional[str] = None,
    *,
    preferred_backend: Optional[str] = None,
):
    normalized_name = storage_code_backbone(name)
    normalized_device = _normalized_device(device)
    backend_choice = _normalized_backbone_backend(preferred_backend)
    if backend_choice in {"auto", "ort"}:
        ort_runner = _load_ort_backbone(normalized_name, device=normalized_device)
        if ort_runner is not None:
            return ort_runner, _BACKBONE_OUTPUT_CHANNELS[normalized_name]
    model, out_ch = _build_torch_backbone_model(normalized_name)
    model.eval().to(normalized_device)
    return model, out_ch


TF = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def _preprocess_roi_batch(roi_images: Sequence[Image.Image], feat_net) -> np.ndarray | torch.Tensor:
    if getattr(feat_net, "runtime_backend", "") != "ort":
        return torch.stack([TF(image) for image in roi_images], dim=0)
    # Keep PIL's exact RGB resize/interpolation. ORT already consumes NumPy;
    # avoid 34 separate Torch conversion/normalization kernel launches.
    batch = np.empty((len(roi_images), 3, 224, 224), dtype=np.float32)
    for index, image in enumerate(roi_images):
        resized = image.resize((224, 224), resample=Image.Resampling.BILINEAR)
        batch[index] = np.asarray(resized).transpose(2, 0, 1)
    batch /= np.float32(255.0)
    batch -= np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
    batch /= np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
    return batch


def _run_embedding_batch(
    feat_net,
    batch: torch.Tensor | np.ndarray,
    *,
    device: Optional[str] = None,
    timing_breakdown: Optional[dict[str, object]] = None,
) -> np.ndarray:
    if getattr(feat_net, "runtime_backend", "") == "ort":
        return feat_net.run(batch, timing_breakdown=timing_breakdown)
    if timing_breakdown is not None:
        batch_size = int(batch.shape[0]) if batch.ndim >= 1 else 0
        timing_breakdown.update(
            {
                "backbone_backend": "torch",
                "backbone_provider": "CUDA" if _device_kind(device) == "cuda" else "CPU",
                "backbone_batch_size": batch_size,
                "backbone_chunk_size": batch_size,
                "backbone_chunk_count": 1 if batch_size else 0,
            }
        )
    batch = batch.to(_normalized_device(device))
    feat = feat_net(batch)
    if isinstance(feat, torch.Tensor):
        return feat.detach().cpu().numpy()
    return np.asarray(feat, dtype=np.float32)


def load_images(folder: str) -> List[str]:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp")
    files: List[str] = []
    for ext in exts:
        files += glob.glob(os.path.join(folder, ext))
    return sorted(files)


def _load_image_rgb(img_path: str) -> Image.Image:
    with Image.open(img_path) as image_raw:
        return image_raw.convert("RGB")


@dataclass
class _ImageRoiContext:
    img_path: str
    # File inputs are RGB. Camera arrays keep their original BGR/gray layout
    # until a crop is requested. Never write into the shared camera frame.
    image: Image.Image | np.ndarray
    width: int
    height: int
    shape_by_label: dict[str, dict]

    def crop_rgb(self, x: int, y: int, w: int, h: int, mask: Optional[np.ndarray]) -> Image.Image:
        if isinstance(self.image, np.ndarray):
            region = self.image[y:y + h, x:x + w]
            if region.dtype == np.uint8:
                # copyTo allocates a new crop and zeros pixels outside the polygon.
                if mask is not None:
                    region = cv2.copyTo(region, mask)
                return _image_from_bgr_array(region)
            crop = _image_from_bgr_array(region)
        else:
            crop = self.image.crop((x, y, x + w, y + h))
        if mask is not None:
            return Image.fromarray(cv2.copyTo(np.asarray(crop), mask))
        return crop


def _build_image_roi_context(img_path: str, *, require_shapes: bool) -> _ImageRoiContext:
    image = _load_image_rgb(img_path)
    width, height = image.size
    shape_by_label: dict[str, dict] = {}
    if require_shapes:
        jpath = labelme_json_of_image(img_path)
        if not os.path.exists(jpath):
            raise FileNotFoundError(f"Missing labelme json: {jpath}")
        with open(jpath, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        shape_by_label = {
            str(shape.get("label", "")): shape
            for shape in data.get("shapes", [])
            if isinstance(shape, dict) and str(shape.get("label", "")).strip()
        }
    return _ImageRoiContext(
        img_path=img_path,
        image=image,
        width=width,
        height=height,
        shape_by_label=shape_by_label,
    )


def _image_from_bgr_array(image_bgr: np.ndarray) -> Image.Image:
    image = np.asarray(image_bgr)
    if image.ndim == 2:
        return Image.fromarray(np.ascontiguousarray(image)).convert("RGB")
    if image.ndim != 3:
        raise ValueError(f"unsupported image shape: {image.shape!r}")
    image = np.ascontiguousarray(image[:, :, :3])
    if cv2 is not None and image.dtype == np.uint8 and image.shape[2] == 3:
        # The camera supplies BGR. Convert channels in native code rather than
        # copying a negative-stride RGB view, then copying it again in PIL.
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    return Image.fromarray(rgb).convert("RGB")


def _build_array_roi_context(
    image_bgr: np.ndarray,
    *,
    shape_by_label: dict[str, dict],
) -> _ImageRoiContext:
    image = np.asarray(image_bgr)
    if image.ndim not in (2, 3):
        raise ValueError(f"unsupported image shape: {image.shape!r}")
    height, width = image.shape[:2]
    normalized_shapes = {
        str(label or ""): dict(shape)
        for label, shape in dict(shape_by_label or {}).items()
        if str(label or "").strip()
    }
    return _ImageRoiContext(
        img_path="",
        image=image,
        width=width,
        height=height,
        shape_by_label=normalized_shapes,
    )


def _shape_bbox_xywh(shape: dict, *, width: int, height: int) -> Tuple[int, int, int, int]:
    points = np.asarray(shape.get("points", []), dtype=np.float32)
    if points.size == 0:
        raise RuntimeError("ROI points empty")
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    x = int(round(float(x_min)))
    y = int(round(float(y_min)))
    w = int(round(float(x_max - x_min)))
    h = int(round(float(y_max - y_min)))
    x, y, w, h = clamp_roi_xywh(x, y, w, h, W=width, H=height)
    return x, y, w, h


def _resolve_roi_image(
    context: _ImageRoiContext,
    *,
    label_name: str = "roi",
    roi_xywh: Optional[Tuple[int, int, int, int]] = None,
) -> Image.Image:
    mask = None
    if roi_xywh is None:
        shape = context.shape_by_label.get(label_name)
        if shape is None:
            if context.img_path:
                raise RuntimeError(f"Label '{label_name}' not found in {labelme_json_of_image(context.img_path)}")
            raise RuntimeError(f"Label '{label_name}' not found in runtime ROI shapes")
        x, y, w, h = _shape_bbox_xywh(shape, width=context.width, height=context.height)
        if cv2 is not None and shape.get("shape_type") == "polygon":
            points = np.asarray(shape.get("points", []), dtype=np.float32)
            if points.shape[0] >= 3:
                polygon = np.round(points - np.array([[x, y]], dtype=np.float32)).astype(np.int32)
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [polygon], 255)
    else:
        x, y, w, h = clamp_roi_xywh(*roi_xywh, W=context.width, H=context.height)

    return context.crop_rgb(x, y, w, h, mask)


@torch.no_grad()
def embed_batch(
    img_path: str,
    feat_net,
    label_names: Sequence[str],
    device: Optional[str] = None,
    roi_xywhs: Optional[Sequence[Optional[Tuple[int, int, int, int]]]] = None,
) -> np.ndarray:
    labels = [str(name or "roi").strip() or "roi" for name in label_names]
    if not labels:
        raise ValueError("label_names cannot be empty")
    if roi_xywhs is not None and len(roi_xywhs) != len(labels):
        raise ValueError("roi_xywhs must have the same length as label_names")

    require_shapes = roi_xywhs is None or any(roi_xywh is None for roi_xywh in roi_xywhs)
    context = _build_image_roi_context(img_path, require_shapes=require_shapes)
    roi_images = []
    for index, label_name in enumerate(labels):
        roi_xywh = roi_xywhs[index] if roi_xywhs is not None else None
        roi_img = _resolve_roi_image(
            context,
            label_name=label_name,
            roi_xywh=roi_xywh,
        )
        roi_images.append(roi_img)

    batch = _preprocess_roi_batch(roi_images, feat_net)
    return _run_embedding_batch(feat_net, batch, device=device)


@torch.no_grad()
def embed_one(
    img_path: str,
    feat_net,
    label_name: str = "roi",
    device: Optional[str] = None,
    roi_xywh: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    embeddings = embed_batch(
        img_path,
        feat_net,
        [label_name],
        device=device,
        roi_xywhs=[roi_xywh],
    )
    return embeddings[0]


def embed_many(
    img_path: str,
    feat_net,
    label_names: Sequence[str],
    device: Optional[str] = None,
) -> np.ndarray:
    labels = [str(name) for name in label_names if str(name).strip()]
    if not labels:
        raise ValueError("label_names cannot be empty")
    parts = [emb for emb in embed_batch(img_path, feat_net, labels, device=device)]
    if len(parts) == 1:
        return parts[0]
    vector = np.concatenate(parts, axis=0)
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return vector


def _normalized_cache_path_text(path: str) -> str:
    return os.path.normcase(os.path.abspath(str(path or "")))


def _file_cache_signature(path: str) -> dict[str, object]:
    normalized = _normalized_cache_path_text(path)
    try:
        stat = os.stat(path)
    except OSError:
        return {
            "path": normalized,
            "exists": False,
        }
    return {
        "path": normalized,
        "exists": True,
        "size": int(stat.st_size),
        "mtime_ns": int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000))),
    }


def _embedding_cache_file(
    cache_dir: str,
    *,
    img_path: str,
    backbone: str,
    labels: Sequence[str],
) -> str:
    labelme_path = labelme_json_of_image(img_path)
    payload = {
        "version": _EMBEDDING_CACHE_VERSION,
        "backbone": learning_backbone_storage_code(backbone),
        "labels": [str(label or "").strip() for label in labels],
        "image": _file_cache_signature(img_path),
        "labelme": _file_cache_signature(labelme_path),
    }
    raw = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return os.path.join(cache_dir, f"{digest}.npz")


def _load_cached_embedding(cache_file: str) -> Optional[np.ndarray]:
    try:
        if not os.path.exists(cache_file):
            return None
        with np.load(cache_file, allow_pickle=False) as data:
            if "embedding" not in data.files:
                return None
            vector = np.asarray(data["embedding"], dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0:
            return None
        return vector
    except Exception:
        return None


def _save_cached_embedding(cache_file: str, vector: np.ndarray) -> None:
    directory = os.path.dirname(cache_file)
    os.makedirs(directory or ".", exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".embedding_", suffix=".npz.tmp", dir=directory or ".")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, embedding=np.asarray(vector, dtype=np.float32))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, cache_file)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _embed_many_cached(
    img_path: str,
    feat_net,
    labels: Sequence[str],
    *,
    backbone: str,
    device: Optional[str] = None,
    cache_dir: Optional[str] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    progress_label: str = "",
) -> np.ndarray:
    label = str(progress_label or os.path.basename(str(img_path or ""))).strip()
    if not cache_dir:
        if callable(progress_callback):
            progress_callback(f"embedding {label}".strip())
        return embed_many(img_path, feat_net, labels, device=device)
    cache_file = _embedding_cache_file(
        cache_dir,
        img_path=img_path,
        backbone=backbone,
        labels=labels,
    )
    cached = _load_cached_embedding(cache_file)
    if cached is not None:
        if callable(progress_callback):
            progress_callback(f"cache {label}".strip())
        return cached
    if callable(progress_callback):
        progress_callback(f"embedding {label}".strip())
    vector = embed_many(img_path, feat_net, labels, device=device)
    try:
        _save_cached_embedding(cache_file, vector)
    except Exception:
        pass
    return vector


@torch.no_grad()
def embed_batch_from_array(
    image_bgr: np.ndarray,
    feat_net,
    label_names: Sequence[str],
    *,
    shape_by_label: dict[str, dict],
    device: Optional[str] = None,
    roi_xywhs: Optional[Sequence[Optional[Tuple[int, int, int, int]]]] = None,
    timing_breakdown: Optional[dict[str, object]] = None,
) -> np.ndarray:
    labels = [str(name or "roi").strip() or "roi" for name in label_names]
    if not labels:
        raise ValueError("label_names cannot be empty")
    if roi_xywhs is not None and len(roi_xywhs) != len(labels):
        raise ValueError("roi_xywhs must have the same length as label_names")

    preprocess_t0 = time.perf_counter()
    context = _build_array_roi_context(image_bgr, shape_by_label=shape_by_label)
    roi_images = []
    for index, label_name in enumerate(labels):
        roi_xywh = roi_xywhs[index] if roi_xywhs is not None else None
        roi_img = _resolve_roi_image(
            context,
            label_name=label_name,
            roi_xywh=roi_xywh,
        )
        roi_images.append(roi_img)

    batch = _preprocess_roi_batch(roi_images, feat_net)
    preprocess_ms = float((time.perf_counter() - preprocess_t0) * 1000.0)
    backbone_t0 = time.perf_counter()
    embeddings = _run_embedding_batch(
        feat_net,
        batch,
        device=device,
        timing_breakdown=timing_breakdown,
    )
    backbone_ms = float((time.perf_counter() - backbone_t0) * 1000.0)
    if timing_breakdown is not None:
        timing_breakdown["roi_preprocess_ms"] = preprocess_ms
        timing_breakdown["backbone_ms"] = backbone_ms
    return embeddings


@torch.no_grad()
def embed_one_from_array(
    image_bgr: np.ndarray,
    feat_net,
    *,
    shape_by_label: dict[str, dict],
    label_name: str = "roi",
    device: Optional[str] = None,
    roi_xywh: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    embeddings = embed_batch_from_array(
        image_bgr,
        feat_net,
        [label_name],
        shape_by_label=shape_by_label,
        device=device,
        roi_xywhs=[roi_xywh],
    )
    return embeddings[0]


@dataclass
class RegisterModel:
    backbone: str
    score_mode: str
    margin: float
    topk: int
    label_name: str = "roi"
    label_names: Optional[List[str]] = None
    device: str = "cpu"
    ok_proto: Optional[np.ndarray] = None
    ng_proto: Optional[np.ndarray] = None
    ok_bank: Optional[np.ndarray] = None
    ng_bank: Optional[np.ndarray] = None

    def is_ready(self) -> bool:
        return (
            self.ok_bank is not None
            and self.ng_bank is not None
            and self.ok_bank.size > 0
            and self.ng_bank.size > 0
        )

    def effective_label_names(self) -> List[str]:
        labels = [str(name) for name in (self.label_names or []) if str(name).strip()]
        if labels:
            return labels
        return [str(self.label_name or "roi")]


def save_register_model_npz(model: RegisterModel, npz_path: str) -> None:
    if not model.is_ready():
        raise RuntimeError("Model is not ready")
    ok_proto = model.ok_proto
    ng_proto = model.ng_proto
    ok_bank = model.ok_bank
    ng_bank = model.ng_bank
    assert ok_proto is not None and ng_proto is not None and ok_bank is not None and ng_bank is not None

    os.makedirs(os.path.dirname(npz_path) or ".", exist_ok=True)
    np.savez_compressed(
        npz_path,
        backbone=np.array([learning_backbone_storage_code(model.backbone)]),
        score_mode=np.array([model.score_mode]),
        margin=np.array([float(model.margin)], dtype=np.float32),
        topk=np.array([int(model.topk)], dtype=np.int32),
        label_name=np.array([model.label_name]),
        label_names=np.array(model.effective_label_names()),
        device=np.array([model.device]),
        ok_proto=ok_proto.astype(np.float32),
        ng_proto=ng_proto.astype(np.float32),
        ok_bank=ok_bank.astype(np.float32),
        ng_bank=ng_bank.astype(np.float32),
    )


def load_register_model_npz(npz_path: str) -> RegisterModel:
    data = np.load(npz_path, allow_pickle=False)
    return RegisterModel(
        backbone=storage_code_backbone(data["backbone"][0]),
        score_mode=str(data["score_mode"][0]),
        margin=float(data["margin"][0]),
        topk=int(data["topk"][0]),
        label_name=str(data["label_name"][0]),
        label_names=[str(value) for value in data["label_names"]]
        if "label_names" in data.files
        else [str(data["label_name"][0])],
        device=str(data["device"][0]),
        ok_proto=data["ok_proto"],
        ng_proto=data["ng_proto"],
        ok_bank=data["ok_bank"],
        ng_bank=data["ng_bank"],
    )


def train_register_model(
    ok_files: Sequence[str],
    ng_files: Sequence[str],
    backbone: str = "b0",
    score_mode: str = "proto",
    margin: float = 0.02,
    topk: int = 3,
    label_name: str = "roi",
    label_names: Optional[Sequence[str]] = None,
    device: Optional[str] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    cache_dir: Optional[str] = None,
    feat_net: Any = None,
) -> RegisterModel:
    if not ok_files or not ng_files:
        raise RuntimeError("Both OK and NG samples are required")
    backbone = storage_code_backbone(backbone)
    device = device or get_device()
    if feat_net is None:
        feat_net, _ = load_backbone(backbone, device=device)
    labels = [str(name) for name in (label_names or [label_name]) if str(name).strip()]
    if not labels:
        labels = ["roi"]

    total = len(ok_files) + len(ng_files)

    def _emit(message: str) -> None:
        if callable(progress_callback):
            progress_callback(message)

    def _stack_group(files: Sequence[str], group: str, offset: int) -> np.ndarray:
        vectors: list[np.ndarray] = []
        group_total = len(files)
        for index, path in enumerate(files, start=1):
            overall_index = offset + index
            progress_label = f"{group} {index}/{group_total} ({overall_index}/{total}) {os.path.basename(path)}"
            vectors.append(
                _embed_many_cached(
                    path,
                    feat_net,
                    labels,
                    backbone=backbone,
                    device=device,
                    cache_dir=cache_dir,
                    progress_callback=_emit,
                    progress_label=progress_label,
                )
            )
        return np.stack(vectors)

    ok_emb = _stack_group(ok_files, "OK", 0)
    ng_emb = _stack_group(ng_files, "NG", len(ok_files))

    ok_proto, ng_proto = compute_prototypes(ok_emb, ng_emb)

    return RegisterModel(
        backbone=backbone,
        score_mode=score_mode,
        margin=float(margin),
        topk=int(topk),
        label_name=labels[0],
        label_names=labels,
        device=device,
        ok_proto=ok_proto,
        ng_proto=ng_proto,
        ok_bank=ok_emb,
        ng_bank=ng_emb,
    )


def train_register_model_from_samples(
    ok_samples: Sequence[Tuple[str, str]],
    ng_samples: Sequence[Tuple[str, str]],
    backbone: str = "b0",
    score_mode: str = "proto",
    margin: float = 0.02,
    topk: int = 3,
    label_name: str = "roi",
    label_names: Optional[Sequence[str]] = None,
    device: Optional[str] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    cache_dir: Optional[str] = None,
    feat_net: Any = None,
) -> RegisterModel:
    """Train one shared model from individually annotated ``(path, ROI)`` samples."""

    def _normalize(samples: Sequence[Tuple[str, str]]) -> list[Tuple[str, str]]:
        normalized: list[Tuple[str, str]] = []
        fallback = str(label_name or "roi").strip() or "roi"
        for entry in samples:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            path = str(entry[0] or "").strip()
            label = str(entry[1] or "").strip() or fallback
            if path:
                normalized.append((path, label))
        return normalized

    normalized_ok = _normalize(ok_samples)
    normalized_ng = _normalize(ng_samples)
    if not normalized_ok or not normalized_ng:
        raise RuntimeError("Both OK and NG samples are required")

    backbone = storage_code_backbone(backbone)
    device = device or get_device()
    if feat_net is None:
        feat_net, _ = load_backbone(backbone, device=device)
    labels = [str(name).strip() for name in list(label_names or []) if str(name).strip()]
    if not labels:
        labels = list(dict.fromkeys(label for _path, label in normalized_ok + normalized_ng))

    total = len(normalized_ok) + len(normalized_ng)

    def _stack(samples: Sequence[Tuple[str, str]], group: str, offset: int) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for index, (path, label) in enumerate(samples, start=1):
            if callable(progress_callback):
                progress_callback(
                    f"{group} {index}/{len(samples)} ({offset + index}/{total}) "
                    f"{os.path.basename(path)} [{label}]"
                )
            embedded = _embed_many_cached(
                path,
                feat_net,
                [label],
                backbone=backbone,
                device=device,
                cache_dir=cache_dir,
            )
            vector = np.asarray(embedded, dtype=np.float32)
            if vector.ndim == 2 and vector.shape[0] == 1:
                vector = vector[0]
            if vector.ndim != 1 or vector.size == 0:
                raise ValueError(
                    f"{group} embedding for {os.path.basename(path)} [{label}] "
                    f"must be a non-empty vector, got shape {vector.shape}"
                )
            vectors.append(vector)
        return np.stack(vectors, axis=0)

    ok_emb = _stack(normalized_ok, "OK", 0)
    ng_emb = _stack(normalized_ng, "NG", len(normalized_ok))
    ok_proto, ng_proto = compute_prototypes(ok_emb, ng_emb)
    return RegisterModel(
        backbone=backbone,
        score_mode=score_mode,
        margin=float(margin),
        topk=int(topk),
        label_name=labels[0],
        label_names=labels,
        device=device,
        ok_proto=ok_proto.astype(np.float32),
        ng_proto=ng_proto.astype(np.float32),
        ok_bank=ok_emb.astype(np.float32),
        ng_bank=ng_emb.astype(np.float32),
    )


def predict_one_with_model(
    e: np.ndarray,
    model: RegisterModel,
) -> Tuple[str, float, float, float]:
    if not model.is_ready():
        raise RuntimeError("Model is not ready")
    ok_proto = model.ok_proto
    ng_proto = model.ng_proto
    ok_bank = model.ok_bank
    ng_bank = model.ng_bank
    assert ok_proto is not None and ng_proto is not None and ok_bank is not None and ng_bank is not None

    return predict_one(
        e,
        ok_proto,
        ng_proto,
        ok_bank,
        ng_bank,
        model.score_mode,
        model.margin,
        model.topk,
    )


__all__ = [
    "RegisterModel",
    "embed_batch",
    "embed_batch_from_array",
    "embed_many",
    "embed_one",
    "embed_one_from_array",
    "describe_backbone_runner",
    "get_device",
    "load_backbone",
    "load_images",
    "load_register_model_npz",
    "export_backbone_onnx",
    "predict_one",
    "predict_one_with_model",
    "save_register_model_npz",
    "score_topk",
    "train_register_model",
    "train_register_model_from_samples",
]

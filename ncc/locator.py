from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from algorithms.image_io import imread
from algorithms.labelme import (
    delete_labelme_shape,
    delete_labelme_shapes,
    labelme_json_of_image,
    list_shapes_from_labelme,
    polygon_points_to_labelme_shape,
    upsert_labelme_shapes,
)
from common.camera_roles import DEFAULT_CAMERA_ROLE, normalize_camera_role
from common.localization_methods import TemplateMatchMiss
from services import lens_correction
from shape.core.recipe_labels import clearable_roi_labels

from .model import NccMatchModel, NccReferenceRegion, load_model, save_model, resolve_asset_path
from .runtime_service import NccCompiledModel


@dataclass(frozen=True)
class ProductNccPaths:
    product_dir: str
    camera_role: str
    role_dir: str
    model_path: str
    legacy_model_path: str


@dataclass(frozen=True)
class NccAutogenRun:
    jpath: str
    written_labels: tuple[str, ...]
    locate_ms: float
    total_ms: float


@dataclass(frozen=True)
class NccRuntimeDetectedShape:
    label_name: str
    shape_type: str
    points: tuple[Tuple[float, float], ...]
    bbox: Tuple[int, int, int, int]


@dataclass(frozen=True)
class NccRuntimeAutogenRun:
    roi_shapes: tuple[NccRuntimeDetectedShape, ...]
    locate_ms: float
    total_ms: float


def _normalize_camera_role(camera_role: str) -> str:
    return normalize_camera_role(camera_role, default=DEFAULT_CAMERA_ROLE)


def product_paths(product_dir: str, camera_role: str = "cam1") -> ProductNccPaths:
    normalized_role = _normalize_camera_role(camera_role)
    scoped_root = lens_correction.asset_root(product_dir, normalized_role)
    role_dir = os.path.join(scoped_root, "ncc", normalized_role)
    return ProductNccPaths(
        product_dir=product_dir,
        camera_role=normalized_role,
        role_dir=role_dir,
        model_path=os.path.join(role_dir, "model.json"),
        legacy_model_path=os.path.join(scoped_root, "ncc_model.json"),
    )


def resolved_model_path_for_product(product_dir: str, camera_role: str = "cam1") -> str:
    paths = product_paths(product_dir, camera_role)
    if os.path.exists(paths.model_path):
        return paths.model_path
    if os.path.exists(paths.legacy_model_path):
        return paths.legacy_model_path
    return paths.model_path


def model_is_ready(product_dir: str, camera_role: str = "cam1") -> bool:
    return os.path.exists(resolved_model_path_for_product(product_dir, camera_role))


def _validate_model_scope(model_path: str, product_dir: str, camera_role: str) -> None:
    if lens_correction.active_signature(product_dir, camera_role) == "raw":
        return
    scoped_root = os.path.normcase(os.path.abspath(lens_correction.asset_root(product_dir, camera_role)))
    candidate = os.path.normcase(os.path.abspath(model_path))
    try:
        valid = os.path.commonpath([candidate, scoped_root]) == scoped_root
    except ValueError:
        valid = False
    if not valid:
        raise lens_correction.LensCorrectionError("NCC model belongs to a different image calibration; create a model for the selected calibration")


def _validate_source_image(model, model_path, product_dir, camera_role):
    if lens_correction.active_signature(product_dir, camera_role) != "raw":
        source = resolve_asset_path(model_path, model.source_image_path)
        lens_correction.validate_prepared_path(str(source), product_dir, camera_role)


def load_model_for_product(product_dir: str, camera_role: str = "cam1") -> NccMatchModel:
    return load_model(resolved_model_path_for_product(product_dir, camera_role))


def save_model_for_product(product_dir: str, model: NccMatchModel, camera_role: str = "cam1") -> str:
    paths = product_paths(product_dir, camera_role)
    os.makedirs(paths.role_dir, exist_ok=True)
    save_model(paths.model_path, model)
    return paths.model_path


def inspection_item_specs_from_ncc_model(model: NccMatchModel | None) -> List[Dict[str, str]]:
    normalized = (model or NccMatchModel()).normalized()
    specs: List[Dict[str, str]] = []
    seen_labels: set[str] = set()
    for index, region in enumerate(list(normalized.reference_regions or []), start=1):
        label_name = str(region.label_name or "").strip() or f"roi{index}"
        if label_name in seen_labels:
            continue
        display_name = str(region.display_name or label_name).strip() or label_name
        specs.append({
            "roi_label": label_name,
            "display_name": display_name,
        })
        seen_labels.add(label_name)
    return specs or [{"roi_label": "roi", "display_name": "roi"}]


def inspection_item_specs_for_product(product_dir: str, camera_role: str = "cam1") -> List[Dict[str, str]]:
    return inspection_item_specs_from_ncc_model(load_model_for_product(product_dir, camera_role))


def output_labels_from_ncc_model(model: NccMatchModel | None) -> List[str]:
    return [spec["roi_label"] for spec in inspection_item_specs_from_ncc_model(model)]


def output_labels_for_product(product_dir: str, camera_role: str = "cam1") -> List[str]:
    return output_labels_from_ncc_model(load_model_for_product(product_dir, camera_role))


def display_names_by_label_for_product(product_dir: str, camera_role: str = "cam1") -> Dict[str, str]:
    return {
        str(spec.get("roi_label", "")).strip(): str(spec.get("display_name", "")).strip()
        for spec in inspection_item_specs_for_product(product_dir, camera_role)
        if str(spec.get("roi_label", "")).strip()
    }


def _region_polygon_points(region: NccReferenceRegion) -> List[Tuple[float, float]]:
    if region.shape_type == "polygon" and len(region.points) >= 3:
        return [(float(x), float(y)) for x, y in region.points]
    if len(region.points) >= 2:
        (x0, y0), (x1, y1) = region.points[:2]
        x_min = min(float(x0), float(x1))
        y_min = min(float(y0), float(y1))
        x_max = max(float(x0), float(x1))
        y_max = max(float(y0), float(y1))
        return [
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max),
        ]
    return []


def _template_roi_quad(model: NccMatchModel) -> np.ndarray | None:
    rect = model.template_roi.normalized()
    if rect.width <= 0 or rect.height <= 0:
        return None
    return np.asarray(
        [
            [float(rect.x), float(rect.y)],
            [float(rect.x + rect.width), float(rect.y)],
            [float(rect.x + rect.width), float(rect.y + rect.height)],
            [float(rect.x), float(rect.y + rect.height)],
        ],
        dtype=np.float32,
    )


def _project_reference_regions(model: NccMatchModel, match_quad: Sequence[Tuple[float, float]]) -> List[Tuple[str, List[Tuple[float, float]]]]:
    normalized = model.normalized()
    if not normalized.reference_regions:
        return []
    src_quad = _template_roi_quad(normalized)
    dst_quad = np.asarray(match_quad, dtype=np.float32)
    if src_quad is None or dst_quad.shape != (4, 2):
        return []
    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)
    projected: List[Tuple[str, List[Tuple[float, float]]]] = []
    for index, region in enumerate(list(normalized.reference_regions or []), start=1):
        points = _region_polygon_points(region)
        if len(points) < 3:
            continue
        src = np.asarray(points, dtype=np.float32).reshape(1, -1, 2)
        dst = cv2.perspectiveTransform(src, matrix).reshape(-1, 2)
        label_name = str(region.label_name or "").strip() or f"roi{index}"
        projected.append((label_name, [(float(x), float(y)) for x, y in dst]))
    return projected


def _bbox_xywh_from_points(points: Sequence[Tuple[float, float]]) -> Tuple[int, int, int, int]:
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return (0, 0, 1, 1)
    x_min = int(np.floor(float(np.min(pts[:, 0]))))
    y_min = int(np.floor(float(np.min(pts[:, 1]))))
    x_max = int(np.ceil(float(np.max(pts[:, 0]))))
    y_max = int(np.ceil(float(np.max(pts[:, 1]))))
    return (x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min))


def _runtime_shapes_from_match(
    model: NccMatchModel,
    match_quad: Sequence[Tuple[float, float]],
) -> tuple[NccRuntimeDetectedShape, ...]:
    projected = _project_reference_regions(model, match_quad)
    if not projected:
        points = tuple((float(x), float(y)) for x, y in match_quad)
        return (
            NccRuntimeDetectedShape(
                label_name="roi",
                shape_type="polygon",
                points=points,
                bbox=_bbox_xywh_from_points(points),
            ),
        )
    shapes: List[NccRuntimeDetectedShape] = []
    for label_name, points_raw in projected:
        points = tuple((float(x), float(y)) for x, y in points_raw)
        if len(points) < 3:
            continue
        shapes.append(
            NccRuntimeDetectedShape(
                label_name=str(label_name or "").strip() or "roi",
                shape_type="polygon",
                points=points,
                bbox=_bbox_xywh_from_points(points),
            )
        )
    return tuple(shapes)


def _existing_shape_labels(tgt_img_path: str, current_labels: Sequence[str]) -> List[str]:
    jpath = labelme_json_of_image(tgt_img_path)
    if not os.path.exists(jpath):
        return []
    current_set = {str(label).strip() for label in list(current_labels or []) if str(label).strip()}
    labels: List[str] = []
    seen: set[str] = set()
    for shape in list_shapes_from_labelme(jpath):
        if not isinstance(shape, dict):
            continue
        label = str(shape.get("label", "")).strip()
        if not label or label in {"anchor", "anchor_mask"} or label in seen:
            continue
        if label not in current_set and label != "roi" and not label.startswith("roi"):
            continue
        labels.append(label)
        seen.add(label)
    return labels


def _delete_stale_ncc_roi_shapes(tgt_img_path: str, model: NccMatchModel) -> List[str]:
    current_labels = output_labels_from_ncc_model(model)
    existing_labels = _existing_shape_labels(tgt_img_path, current_labels)
    labels_to_clear, clear_mode = clearable_roi_labels(
        current_labels,
        existing_labels,
        prefer_stale_only=True,
    )
    if clear_mode != "stale_only":
        return []
    removed: List[str] = []
    for label in labels_to_clear:
        try:
            if delete_labelme_shape(tgt_img_path, label_name=label):
                removed.append(label)
        except Exception:
            continue
    return removed


def _delete_current_ncc_roi_shapes(tgt_img_path: str, model: NccMatchModel) -> List[str]:
    labels = [str(label).strip() for label in output_labels_from_ncc_model(model) if str(label).strip()]
    if "roi" not in labels:
        labels.append("roi")
    if not labels:
        return []
    try:
        removed_count = int(delete_labelme_shapes(tgt_img_path, labels))
    except Exception:
        return []
    return labels[:removed_count] if removed_count > 0 else []


def autogen_roi_json_from_ncc_timed(
    tgt_img_path: str,
    product_dir: str,
    *,
    camera_role: str = "cam1",
    model_path: str | None = None,
    model: NccMatchModel | None = None,
    compiled_model: NccCompiledModel | None = None,
) -> NccAutogenRun:
    total_t0 = time.perf_counter()
    active_model_path = model_path or resolved_model_path_for_product(product_dir, camera_role)
    _validate_model_scope(active_model_path, product_dir, camera_role)
    if compiled_model is not None and lens_correction.active_signature(product_dir, camera_role) != "raw":
        _validate_model_scope(compiled_model.model_path, product_dir, camera_role)
    if not os.path.exists(active_model_path):
        raise FileNotFoundError(f"Missing NCC model: {active_model_path}")

    active_model = (model or getattr(compiled_model, "model", None) or load_model(active_model_path)).normalized()
    _validate_source_image(active_model, active_model_path, product_dir, camera_role)
    tgt_img_path = lens_correction.prepare_path(tgt_img_path, product_dir, camera_role)
    lens_correction.validate_prepared_path(tgt_img_path, product_dir, camera_role)
    scene = imread(tgt_img_path, cv2.IMREAD_COLOR)
    if scene is None:
        raise FileNotFoundError(tgt_img_path)

    compiled = compiled_model or NccCompiledModel(active_model_path, active_model)
    should_close = compiled_model is None
    try:
        locate_t0 = time.perf_counter()
        response = compiled.match(
            scene,
            options=active_model.options,
            search_roi=active_model.search_roi.to_xywh() if active_model.search_roi is not None else None,
        )
        locate_ms = (time.perf_counter() - locate_t0) * 1000.0
    finally:
        if should_close:
            compiled.close()

    if not response.matches:
        _delete_current_ncc_roi_shapes(tgt_img_path, active_model)
        raise TemplateMatchMiss("NCC did not find any match.")

    _delete_stale_ncc_roi_shapes(tgt_img_path, active_model)

    top1 = response.matches[0]
    projected = _project_reference_regions(active_model, top1.quad)
    written_labels: List[str] = []
    jpath = ""
    if projected:
        shapes: List[dict] = []
        for label_name, points in projected:
            shapes.append(polygon_points_to_labelme_shape(points, label_name=label_name))
            written_labels.append(label_name)
        jpath = upsert_labelme_shapes(tgt_img_path, shapes)
    else:
        shape = polygon_points_to_labelme_shape(list(top1.quad), label_name="roi")
        jpath = upsert_labelme_shapes(tgt_img_path, [shape])
        written_labels.append("roi")

    total_ms = (time.perf_counter() - total_t0) * 1000.0
    return NccAutogenRun(
        jpath=jpath,
        written_labels=tuple(written_labels),
        locate_ms=locate_ms,
        total_ms=total_ms,
    )


def autogen_runtime_roi_shapes_timed(
    scene_bgr: np.ndarray,
    product_dir: str,
    *,
    camera_role: str = "cam1",
    model_path: str | None = None,
    model: NccMatchModel | None = None,
    compiled_model: NccCompiledModel | None = None,
) -> NccRuntimeAutogenRun:
    total_t0 = time.perf_counter()
    active_model_path = model_path or resolved_model_path_for_product(product_dir, camera_role)
    _validate_model_scope(active_model_path, product_dir, camera_role)
    if compiled_model is not None and lens_correction.active_signature(product_dir, camera_role) != "raw":
        _validate_model_scope(compiled_model.model_path, product_dir, camera_role)
    if not os.path.exists(active_model_path):
        raise FileNotFoundError(f"Missing NCC model: {active_model_path}")
    if scene_bgr is None:
        raise ValueError("scene_bgr is required")

    active_model = (model or getattr(compiled_model, "model", None) or load_model(active_model_path)).normalized()
    _validate_source_image(active_model, active_model_path, product_dir, camera_role)
    compiled = compiled_model or NccCompiledModel(active_model_path, active_model)
    should_close = compiled_model is None
    try:
        locate_t0 = time.perf_counter()
        response = compiled.match(
            np.asarray(scene_bgr),
            options=active_model.options,
            search_roi=active_model.search_roi.to_xywh() if active_model.search_roi is not None else None,
        )
        locate_ms = (time.perf_counter() - locate_t0) * 1000.0
    finally:
        if should_close:
            compiled.close()

    if not response.matches:
        raise TemplateMatchMiss("NCC did not find any match.")

    total_ms = (time.perf_counter() - total_t0) * 1000.0
    return NccRuntimeAutogenRun(
        roi_shapes=_runtime_shapes_from_match(active_model, response.matches[0].quad),
        locate_ms=locate_ms,
        total_ms=total_ms,
    )


__all__ = [
    "NccAutogenRun",
    "NccRuntimeAutogenRun",
    "NccRuntimeDetectedShape",
    "ProductNccPaths",
    "autogen_roi_json_from_ncc_timed",
    "autogen_runtime_roi_shapes_timed",
    "display_names_by_label_for_product",
    "inspection_item_specs_for_product",
    "inspection_item_specs_from_ncc_model",
    "load_model_for_product",
    "model_is_ready",
    "output_labels_for_product",
    "output_labels_from_ncc_model",
    "product_paths",
    "resolved_model_path_for_product",
    "save_model_for_product",
]

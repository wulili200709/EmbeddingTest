"""Bridge the gradient matcher to the Shape editor and ROI-following pipeline."""
from __future__ import annotations

import math

import cv2
import numpy as np

from common.localization_methods import TemplateMatchMiss

from .core.template_core import (
    angle_deg_to_label, build_mask_from_rects, load_class_source_assets, make_class_source_payload,
    roi_level_shapes_from_image, sync_levels_from_level0,
)
from .like_matcher import Feature, Match, ShapeLikeDetector, TemplateLevel


class GradientDetector(ShapeLikeDetector):
    model_format = "shape_gradient_model_v1"

    def __init__(self, **params):
        super().__init__(**params)
        # Keep contour-only installations usable without the gradient extension.
        import shape_gradient
        backend = "avx2" if shape_gradient.avx2_available() else "scalar"
        self.matcher = shape_gradient.GradientMatcher(backend=backend)

    def _search_depth(self, width, height, pose):
        # Start coarse enough to avoid a dense full-frame scan, while retaining
        # at least 48 pixels across the smallest target in each added level.
        min_scale = min(pose["scale_start"], pose["scale_end"])
        short_side = min(width, height) * min_scale
        depth = self.pyramid_levels
        while depth < 6 and short_side / (2 ** depth) >= 48:
            depth += 1
        return depth

    def _train_levels(self, image, mask, depth):
        self.matcher.add_template(
            image, mask=mask, num_features=self.num_features, pyramid_levels=depth,
            weak_threshold=self.weak_threshold, strong_threshold=self.strong_threshold,
        )
        return self.matcher.feature_levels()

    def extract(self, image, mask):
        # The editor displays only the full-resolution directions.
        rows = self._train_levels(image, mask, 1)
        return self._editor_level(image.shape[1], image.shape[0], rows[0])

    @staticmethod
    def _editor_level(width, height, rows):
        cx, cy = (width - 1) / 2, (height - 1) / 2
        features = []
        for x, y, dx, dy in rows:
            theta = math.degrees(math.atan2(dy, dx)) % 360
            features.append(Feature(round(x + cx), round(y + cy), angle_deg_to_label(theta), theta))
        return TemplateLevel(width=width - 1, height=height - 1, features=features)

    def _edited_levels(self, image, mask, editor_level, depth):
        h, w = image.shape[:2]
        shapes = roi_level_shapes_from_image(image, depth)
        levels = sync_levels_from_level0(editor_level, shapes)
        rows = []
        for index, level in enumerate(levels):
            if min(shapes[index]) < 8:
                break
            factor = 2 ** index
            cx, cy = (w - 1) / (2 * factor), (h - 1) / (2 * factor)
            features = [
                (f.x - cx, f.y - cy, math.cos(math.radians(f.theta)), math.sin(math.radians(f.theta)))
                for f in level.features
                if mask[min(f.y * factor, h - 1), min(f.x * factor, w - 1)]
            ]
            minimum = 3 if index < self.pyramid_levels else 8
            if len(features) < minimum:
                break
            rows.append(features)
        return rows

    @classmethod
    def build(cls, payload):
        image, rect, masks = payload["roi_img"], payload["roi_rect"], payload["mask_rects"]
        class_id = payload["class_id"]
        detector = cls(num_features=payload["num_features"], T_levels=payload["levels"],
                       weak_threshold=payload["weak_threshold"], strong_threshold=payload["strong_threshold"])
        mask = build_mask_from_rects(rect.w, rect.h, masks)
        depth = detector._search_depth(rect.w, rect.h, payload["pose"])
        edited = payload["original_editor_levels"]
        if edited:
            rows = detector._edited_levels(image, mask, edited[0], depth)
            detector.matcher.restore_features(rect.w, rect.h, rows)
        else:
            rows = detector._train_levels(image, mask, depth)
        level = detector._editor_level(rect.w, rect.h, rows[0])
        detector.set_class_source(class_id, make_class_source_payload(
            image, mask, rect, masks, [], payload["pose"], payload["original_mode"], payload["source_image_path"],
        ))
        detector.set_original_editor_levels(class_id, [level])
        return detector

    def to_model(self):
        class_id, = self.class_ids()
        return {
            "format": self.model_format,
            "params": {"num_features": self.num_features, "T_levels": self.T_at_level,
                       "weak_threshold": self.weak_threshold, "strong_threshold": self.strong_threshold},
            "classes": {class_id: {**self.get_class_source(class_id), "features": self.matcher.feature_levels()}},
        }

    @classmethod
    def from_model(cls, data):
        detector = cls(**data["params"])
        (class_id, entry), = data["classes"].items()
        source = entry["source"]
        w, h = int(source["roi_w"]), int(source["roi_h"])
        rows = entry["features"]
        detector.set_class_source(class_id, {k: entry[k] for k in ("source", "pose_infos", "original_mode")})
        level = detector._editor_level(w, h, rows[0])
        depth = detector._search_depth(w, h, entry["pose_infos"]["ui"])
        # Older model files stopped at the editor's configured depth. Append
        # proposal levels once on load; keep every authored scoring layer.
        if len(rows) == detector.pyramid_levels and len(rows) < depth:
            _, image, mask, _, _ = load_class_source_assets(detector, class_id)
            if entry["original_mode"] == "manual_points":
                pyramid = detector._edited_levels(image, mask, level, depth)
            else:
                pyramid = detector._train_levels(image, mask, depth)
            rows = rows + pyramid[len(rows):]
        detector.matcher.restore_features(w, h, rows)
        detector.set_original_editor_levels(class_id, [level])
        return detector

    def get_templates(self, class_id, template_id, backend="gradient"):
        return self.original_editor_levels[class_id]

    def best_match(self, scene, recipe, scene_mask):
        class_id, = self.class_ids()
        if recipe.class_id and recipe.class_id != class_id:
            raise RuntimeError(f"梯度模板类别与配方不一致，模型为 {class_id}，配方为 {recipe.class_id}")
        source = self.class_sources[class_id]
        pose = source["pose_infos"]["ui"]
        # The contour editor specifies OpenCV angles (positive counterclockwise).
        low, high = sorted((pose["angle_start"], pose["angle_end"]))
        min_scale, max_scale = sorted((pose["scale_start"], pose["scale_end"]))
        hits = self.matcher.match(
            scene, min_score=max(1e-9, recipe.threshold / 100),
            angle_start=-high, angle_extent=min(360., high - low), angle_step=pose["angle_step"],
            scale_min=min_scale, scale_max=max_scale, scale_step=pose["scale_step"],
            max_matches=1 if scene_mask is None else 0, max_overlap=recipe.nms_iou or 1.,
            overlap_metric="iou",
        )
        for hit in hits:
            x, y = hit.center
            if scene_mask is not None:
                ix, iy = round(x), round(y)
                if not (0 <= iy < scene_mask.shape[0] and 0 <= ix < scene_mask.shape[1] and scene_mask[iy, ix]):
                    continue
            w, h = source["source"]["roi_w"], source["source"]["roi_h"]
            center = ((w - 1) / 2., (h - 1) / 2.)
            transform = cv2.getRotationMatrix2D(center, -hit.angle, hit.scale)
            transform[:, 2] += np.asarray(hit.center) - center
            return Match(round(x), round(y), hit.score * 100, class_id, 0, backend="gradient",
                         refined_quad=list(hit.quad), refined_scale=hit.scale,
                         refined_angle_deg=-hit.angle, roi_transform=transform)
        raise TemplateMatchMiss("match failure")

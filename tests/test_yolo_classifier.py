from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from application import AlgorithmController, SUPPORTED_LEARNING_ALGORITHMS
from algorithms.yolo_classifier import (
    _input_tensor, classifier_paths, letterbox, prepared_roi_from_bgr, prepared_roi_from_path,
)
from common.algorithm_codes import learning_backbone_storage_code, storage_code_backbone
from infrastructure.product_params import ProductRuntimeParams


class YoloClassifierIntegrationTests(unittest.TestCase):
    def test_camera_only_converts_crop_and_matches_full_frame_rgb(self) -> None:
        frame = np.random.default_rng(21).integers(0, 256, (84, 126, 4), dtype=np.uint8)
        polygon = {"shape_type": "polygon", "points": [[-2.5, 4], [39.5, 20], [6, 43]]}
        rectangle = {"points": [[7, 8], [190, 35]]}
        for src in (frame[:, :, 0], frame[:, :, :3].copy(), frame, frame[::2, ::-1, :3]):
            with self.subTest(shape=src.shape):
                src.setflags(write=False)
                before = src.copy()
                if src.ndim == 2:
                    rgb = cv2.cvtColor(src, cv2.COLOR_GRAY2RGB)
                else:
                    rgb = cv2.cvtColor(np.ascontiguousarray(src[:, :, :3]), cv2.COLOR_BGR2RGB)
                # Reference from the former full-frame path, with clipped, overlapping ROIs.
                triangle = rgb[4:43, :42].copy()
                mask = np.zeros(triangle.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [np.array([[-2, 0], [40, 16], [6, 39]], dtype=np.int32)], 255)
                triangle[mask == 0] = 0
                with patch.object(cv2, "cvtColor", wraps=cv2.cvtColor) as convert:
                    actual = [prepared_roi_from_bgr(src, s, size=96) for s in (polygon, rectangle)]
                sizes = [call.args[0].shape[:2] for call in convert.call_args_list]
                self.assertEqual(sizes, [triangle.shape[:2], (27, src.shape[1] - 7)])
                for result, crop in zip(actual, (triangle, rgb[8:35, 7:])):
                    expected = letterbox(Image.fromarray(crop), size=96)
                    np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))
                    np.testing.assert_array_equal(_input_tensor(result, 96), _input_tensor(expected, 96))
                np.testing.assert_array_equal(src, before)

    def test_invalid_roi_does_not_convert_frame(self) -> None:
        with patch.object(cv2, "cvtColor", wraps=cv2.cvtColor) as convert:
            with self.assertRaisesRegex(RuntimeError, "ROI points"):
                prepared_roi_from_bgr(np.zeros((30, 60, 3), dtype=np.uint8), {"points": []})
            with self.assertRaisesRegex(ValueError, "unsupported runtime image"):
                prepared_roi_from_bgr(np.zeros((30, 60, 2), dtype=np.uint8), {})
            convert.assert_not_called()

    def test_yolo_is_learning_but_not_embedding(self) -> None:
        controller = AlgorithmController()
        self.assertIn("yolov8n_cls", SUPPORTED_LEARNING_ALGORITHMS)
        self.assertTrue(controller.is_yolo_algorithm("yolov8n_cls"))
        self.assertFalse(controller.is_embedding_algorithm("yolov8n_cls"))
        self.assertEqual(learning_backbone_storage_code("yolov8n_cls"), "y8ncls")
        self.assertEqual(storage_code_backbone("y8ncls"), "yolov8n_cls")

    def test_classifier_paths_are_scoped_to_tool_model_key(self) -> None:
        paths = classifier_paths("C:/product", "cam1__part")
        self.assertEqual(paths.onnx.name, "cam1__part_y8ncls.onnx")
        self.assertEqual(paths.pt.name, "cam1__part_y8ncls.pt")
        self.assertEqual(paths.metadata.name, "cam1__part_y8ncls.json")

    def test_roi_preparation_masks_polygon_and_letterboxes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"
            Image.new("RGB", (80, 40), (255, 255, 255)).save(image_path)
            image_path.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "shapes": [
                            {
                                "label": "roi1",
                                "shape_type": "polygon",
                                "points": [[10, 5], [70, 5], [40, 35]],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            prepared = prepared_roi_from_path(image_path, "roi1")
            array = np.asarray(prepared)
            self.assertEqual(prepared.size, (224, 224))
            self.assertTrue(np.any(np.all(array == 0, axis=2)))
            self.assertTrue(np.any(np.all(array == 114, axis=2)))

    def test_yolo_parameters_round_trip_in_product_payload(self) -> None:
        params = ProductRuntimeParams(
            yolo_epochs=12,
            yolo_batch=4,
            yolo_ng_threshold=0.65,
        )
        restored = ProductRuntimeParams.from_dict(params.to_dict())
        self.assertEqual(restored.yolo_epochs, 12)
        self.assertEqual(restored.yolo_batch, 4)
        self.assertAlmostEqual(restored.yolo_ng_threshold, 0.65)


if __name__ == "__main__":
    unittest.main()

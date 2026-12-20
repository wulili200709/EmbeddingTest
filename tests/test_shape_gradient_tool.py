"""Exercise the actual gradient extension through the shared editor and runtime."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PySide6 import QtCore, QtWidgets

from algorithms.image_io import imwrite
from common.localization_methods import TemplateMatchMiss, is_template_match_miss
from shape.core import locator
from shape.core.recipe import load_recipe
from shape.core.template_core import MaskRect, RoiRect
from shape.gradient_detector import GradientDetector
from shape.like_matcher import load_detector_model
from ui.shape_template.template_page_pyside6 import ShapeTemplateDialog


class ShapeGradientToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_no_detection_is_a_point_miss_but_wrong_template_class_is_an_error(self):
        image = np.zeros((200, 240, 3), np.uint8)
        cv2.putText(image, "R7", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 7)
        detector = GradientDetector.build(dict(
            class_id="part", roi_img=image, roi_rect=RoiRect(0, 0, 240, 200), mask_rects=[],
            levels=[4, 8], num_features=64, weak_threshold=30, strong_threshold=60,
            original_mode="auto", original_editor_levels=None, source_image_path="",
            pose=dict(angle_start=0, angle_end=0, angle_step=1, scale_start=1, scale_end=1, scale_step=.05),
        ))
        recipe = SimpleNamespace(class_id="part", threshold=60, nms_iou=.3)
        with self.assertRaises(TemplateMatchMiss):
            detector.best_match(np.zeros_like(image), recipe, None)
        recipe.class_id = "other"
        with self.assertRaises(RuntimeError) as mismatch:
            detector.best_match(image, recipe, None)
        self.assertFalse(is_template_match_miss(mismatch.exception))

    def test_large_template_adds_coarse_levels_to_new_and_existing_models(self):
        image = np.zeros((320, 400, 3), np.uint8)
        cv2.putText(image, "R7", (60, 235), cv2.FONT_HERSHEY_SIMPLEX, 5, (255, 255, 255), 9)
        pose = dict(angle_start=-15, angle_end=20, angle_step=1, scale_start=1, scale_end=1, scale_step=.05)
        payload = dict(class_id="part", roi_img=image, roi_rect=RoiRect(0, 0, 400, 320),
                       mask_rects=[MaskRect(108, 110, 40, 30)], levels=[4, 8], num_features=128,
                       weak_threshold=30, strong_threshold=60, original_mode="auto", original_editor_levels=None,
                       pose=pose, source_image_path="")
        auto = GradientDetector.build(payload)
        edited = auto.get_original_editor_levels("part")
        del edited[0].features[::3]
        manual = GradientDetector.build(dict(payload, original_mode="manual_points", original_editor_levels=edited))
        for detector in (auto, manual):
            with self.subTest(mode=detector.class_sources["part"]["original_mode"]):
                data = detector.to_model()
                entry = data["classes"]["part"]
                full = entry["features"]
                self.assertEqual(len(full), 3)
                entry["features"] = full[:2]  # previously saved two-level template
                restored = GradientDetector.from_model(data)
                restored_levels = restored.matcher.feature_levels()
                self.assertEqual(restored_levels[:2], full[:2])
                # Manual directions pass through angle -> float32 vector on
                # disk. Only the newly generated proposal layer is rounded.
                np.testing.assert_allclose(restored_levels[2], full[2], rtol=0, atol=1e-7)
                self.assertEqual(entry["features"], full[:2])
                # New files already contain the coarse levels. Loading and
                # matching them must not regenerate those levels from the ROI.
                with patch.object(GradientDetector, "_train_levels", side_effect=AssertionError):
                    reloaded = GradientDetector.from_model(restored.to_model())
                    hit, = reloaded.matcher.match(image, angle_start=0, angle_extent=0, max_matches=1)
                np.testing.assert_allclose(hit.center, (199.5, 159.5), atol=1)
        # The smallest allowed object size controls the useful coarse depth.
        small = GradientDetector.build(dict(payload, pose=dict(pose, scale_start=.5)))
        self.assertEqual(len(small.matcher.feature_levels()), 2)

    def test_create_reopen_find_and_follow_group_on_transformed_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref_path, scene_path = root / "ref.png", root / "test.png"
            ref = np.zeros((200, 240, 3), np.uint8)
            cv2.putText(ref, "R", (39, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (230, 230, 230), 4)
            cv2.circle(ref, (81, 58), 5, (160, 160, 160), -1)
            ref[64:88, 137:161] = np.random.default_rng(42).integers(0, 256, (24, 24, 1), np.uint8)
            matrix = cv2.getRotationMatrix2D((63.5, 73.5), -12, 1.10)
            matrix[:, 2] += (24, 15)
            scene = cv2.warpAffine(ref, matrix, (240, 200))
            self.assertTrue(imwrite(ref_path, ref))
            self.assertTrue(imwrite(scene_path, scene))

            old_paths = locator.product_paths(folder)
            Path(old_paths.role_dir).mkdir(parents=True)
            Path(old_paths.model_path).write_bytes(b"existing contour model")
            dialog = ShapeTemplateDialog(product_name="part", product_dir=folder, method="shape_gradient",
                                         initial_image_path=str(ref_path))
            self.addCleanup(dialog.close)
            self.assertEqual(dialog.tabs.count(), 4)
            self.assertEqual(dialog.cmb_backend_find.currentText(), "Gradient")
            dialog.template_roi = RoiRect(30, 40, 68, 68)
            self.assertTrue(dialog._extract_points_from_roi(show_errors=False))
            # Check that a deleted direction point stays deleted after saving.
            self.assertTrue(dialog._delete_feature_index(0))
            feature_count = len(dialog.editor_levels[0].features)
            dialog.spin_angle_start.setValue(-16)
            dialog.spin_angle_end.setValue(-8)
            dialog.spin_scale_start.setValue(1.05)
            dialog.spin_scale_end.setValue(1.15)
            dialog._reference_regions = [
                {"output_label": "roi1", "shape_type": "rectangle", "points": [[138, 65], [160, 87]],
                 "group_id": "mark"}
            ]
            dialog._localization_groups = [
                {"id": "mark", "points": [[137, 64], [161, 88]], "search_radius": 7, "min_score": 0.55}
            ]
            dialog._search_roi_points = [[32, 38], [152, 145]]
            with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "critical") as errors:
                dialog._build_and_save()
                deadline = time.monotonic() + 10
                while dialog._build_thread is not None and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.002)
                self.assertIsNone(dialog._build_thread)
                self.assertFalse(errors.called, errors.call_args)
            self.assertEqual(Path(old_paths.model_path).read_bytes(), b"existing contour model")
            self.assertFalse(Path(old_paths.recipe_path).exists())
            self.assertFalse(locator.recipe_is_ready(folder, "cam2", "shape_gradient"))
            paths = dialog.paths
            self.assertEqual(load_recipe(paths.recipe_path).backend, "gradient")
            self.assertEqual(len(load_detector_model(paths.model_path).get_original_editor_levels("part")[0].features),
                             feature_count)
            dialog.close()

            reopened = ShapeTemplateDialog(product_name="part", product_dir=folder, method="shape_gradient")
            self.addCleanup(reopened.close)
            self.assertEqual(reopened.template_roi, RoiRect(30, 40, 68, 68))
            self.assertEqual(len(reopened._localization_groups), 1)
            self.assertFalse(reopened.chk_enable_groups.isChecked())
            item = QtWidgets.QListWidgetItem()
            item.setData(QtCore.Qt.UserRole, str(scene_path))
            reopened._run_find_for_item(item)
            summary = reopened._find_result_cache[str(scene_path)]
            self.assertEqual(summary["kind"], "success", summary)
            reopened.chk_enable_groups.setChecked(True)
            reopened._run_find_for_item(item)
            group = reopened._find_result_cache[str(scene_path)]["group_results"][0]
            self.assertTrue(group["valid"], group)
            run = locator.autogen_runtime_roi_shapes_timed(scene, str(ref_path), folder, method="shape_gradient")
            self.assertEqual(run.result.match.backend, "gradient")
            self.assertAlmostEqual(run.result.match.refined_angle_deg, -12, delta=1)
            self.assertAlmostEqual(run.result.match.refined_scale, 1.1, delta=0.03)
            expected = np.asarray([[138, 65], [160, 65], [160, 87], [138, 87]]) @ matrix[:, :2].T + matrix[:, 2]
            np.testing.assert_allclose(run.roi_shapes[0].points, expected, atol=1.2)
            reopened.close()

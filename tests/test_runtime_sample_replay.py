import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtWidgets

from algorithms.image_io import imwrite
from application import ProductSession
from application.runtime.preview_frame import RuntimePreviewShape
from application.runtime_context import RuntimeFrameBatchPrediction
from domain import InspectionItem
from ui.runtime import sample_replay as replay


class SampleReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.session = ProductSession(self.tmp.name)
        self.session.load()
        self.session.switch_product("Default")
        self.paths = []
        for i in range(2):
            path = Path(self.tmp.name) / f"Cam1_7 ({i+1}).bmp"
            self.assertTrue(imwrite(path, np.full((120, 160, 3), i * 180, np.uint8)))
            self.paths.append(str(path))

    def test_current_sample_list_only(self):
        page = SimpleNamespace(session=self.session, _selected_image_list_camera_role=lambda: "cam2")
        calls = []
        page._sample_paths_for_kind = lambda kind, role: calls.append((kind, role)) or self.paths
        with patch.object(replay, "SampleReplayDialog") as dialog:
            replay.replay_test_samples(None, page)
            self.assertEqual([("test", "cam2")], calls)
            self.assertEqual("cam2", dialog.call_args.args[1].role)
            self.assertEqual(self.paths, dialog.call_args.args[2])
            dialog.return_value.exec.assert_called_once()
        page._sample_paths_for_kind = lambda *args: []
        with patch.object(replay.QtWidgets.QMessageBox, "information") as msg:
            replay.replay_test_samples(None, page)
            msg.assert_called_once()

    def test_frame_inference_and_navigation(self):
        class Predictor:
            inspection_items = [
                InspectionItem(item_id=role, display_name="Clip", camera_id=role,
                               roi_label="roi1", algorithm_code="meanintensity")
                for role in ("cam1", "cam2")
            ]

            def predict_items_batch_from_frame(self, image, *, camera_role, items, image_prepared):
                if not image_prepared or [x.camera_id for x in items] != ["cam1"]:
                    raise AssertionError("wrong camera or unprepared frame")
                verdict = "OK" if image.mean() < 100 else "NG"
                return RuntimeFrameBatchPrediction(
                    rows=[{"pred": verdict}], match_ms=1.0,
                    roi_shapes=(RuntimePreviewShape("roi1", "rectangle", ((10, 30), (50, 75))),),
                )

        def complete():
            dialog.future.result(timeout=10)
            dialog._completed()

        with patch.object(replay, "ProductRuntimeContext", return_value=Predictor()) as context:
            inspector = replay.ReplayInspector(self.session, "cam1")
            dialog = replay.SampleReplayDialog(None, inspector, self.paths + [self.paths[0]+".missing"])
            self.addCleanup(dialog.close)
            dialog.show()
            dialog.play.click()
            complete()
            self.app.processEvents()
            self.assertFalse(dialog.timer.isActive())
            self.assertEqual(dialog.results, {0: "OK"})
            self.assertEqual(dialog.page._camera_preview_sources["cam1"].roi_shapes[0].label, "roi1")
            self.assertFalse(dialog.page.btn_simulate_foot.isVisible())
            dialog.play.click()
            complete()
            self.assertTrue(dialog.timer.isActive())
            self.assertEqual(dialog.page.lbl_final_result.text(), "NG")
            dialog.previous.click()
            complete()
            self.assertEqual(dialog.page.lbl_ok_count.text(), "OK: 1")
            self.assertEqual(dialog.page.lbl_ng_count.text(), "NG: 1")
            dialog._select(2)
            with self.assertRaises(FileNotFoundError):
                dialog.future.result(timeout=10)
            dialog._completed()
            self.assertEqual(dialog.results[2], "ERROR")
            self.assertIsNone(dialog.page._camera_preview_sources["cam1"])
            self.assertFalse(dialog.playing)
            dialog.play.click()
            complete()
            self.assertEqual(dialog.results, {0: "OK"})
            self.assertEqual(context.call_count, 1)
            self.assertFalse(context.call_args.kwargs["persist_synced_items"])
            self.assertFalse(Path(self.paths[0]).with_suffix(".json").exists())
            dialog.close()
            self.assertFalse(dialog.timer.isActive())

    def test_match_failure_still_shows_the_current_image(self):
        worker = replay.ReplayInspector(self.session, "cam1")
        with patch.object(replay, "ProductRuntimeContext", side_effect=RuntimeError("match failure")):
            frame, response, error = worker.inspect(self.paths[1])
        self.assertEqual(error, "match failure")
        self.assertIsNone(response)
        self.assertEqual(180, frame.image_bgr.mean())
        self.assertEqual((), frame.roi_shapes)

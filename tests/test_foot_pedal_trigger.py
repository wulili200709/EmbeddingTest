import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets

from application.runtime.controller import RuntimeController
from devices.di_monitor import DiMonitor
from devices.io_mapping import IoMapping


class FootPedalTriggerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_each_debounced_press_queues_one_inspection_on_controller_thread(self):
        self.check_pedal(IoMapping.default_debug_mapping())

    def test_legacy_pedal_mapping_without_ng_box_still_triggers(self):
        self.check_pedal(IoMapping.from_dict({"foot_switch_di": "DI0"}))

    def test_active_yaml_input_replaces_pedal_until_disabled(self):
        from services.inspection_workflow import save_product, io_example
        with tempfile.TemporaryDirectory() as folder, patch(
            "infrastructure.audit_store.default_audit_db_path", return_value=Path(folder) / "audit.db"
        ):
            product = Path(folder)
            ctrl = RuntimeController(SimpleNamespace(product_dir=product), Mock(), Mock())
            self.addCleanup(ctrl.shutdown_trigger_worker)
            self.addCleanup(ctrl.shutdown_persistence)
            ctrl._submit_trigger_task = Mock()
            mapping = IoMapping.from_json_file(Path(__file__).resolve().parents[1] / "config/defaults/io_mapping.json")
            levels = dict.fromkeys(mapping.di_names(), False)
            ctrl._io_controller = Mock(is_open=True, mapping=mapping, read_input=levels.__getitem__)
            source = io_example().replace("foot_switch, 方式: 上升沿", "工件到位, 方式: 下降沿")
            save_product(product, source, None)
            with patch.object(DiMonitor, "start", DiMonitor._initialize_states):
                ctrl._start_di_poller_if_available()
            self.addCleanup(ctrl._stop_di_poller)
            def change(name, state, t):
                levels[name] = state
                ctrl._di_poller._process_input(name, t)
                ctrl._di_poller._process_input(name, t + .08)
                self.app.processEvents()
            change("foot_switch", True, 1)
            change("reserved_in_2", True, 2)
            ctrl._submit_trigger_task.assert_not_called()
            change("reserved_in_2", False, 3)
            ctrl._submit_trigger_task.assert_called_once()
            self.assertEqual(ctrl._submit_trigger_task.call_args.args[-1][2:], ("reserved_in_2", "下降沿"))
            ctrl._manual_motion_active = True
            change("reserved_in_2", True, 4)
            change("reserved_in_2", False, 5)
            ctrl._manual_motion_active = False
            ctrl._submit_trigger_task.assert_called_once()
            save_product(product, None, source)
            change("foot_switch", False, 6)
            change("foot_switch", True, 7)
            self.assertEqual(ctrl._submit_trigger_task.call_count, 2)
            self.assertEqual(ctrl._submit_trigger_task.call_args.kwargs["description"], "foot trigger")

    def check_pedal(self, mapping):
        with tempfile.TemporaryDirectory() as folder, patch(
            "infrastructure.audit_store.default_audit_db_path", return_value=Path(folder) / "audit.db"
        ):
            ctrl = RuntimeController(SimpleNamespace(product_dir=folder), Mock(), Mock())
            self.addCleanup(ctrl.shutdown_trigger_worker)
            self.addCleanup(ctrl.shutdown_persistence)
            submit_threads = []
            ctrl._submit_trigger_task = Mock(side_effect=lambda *a, **kw: submit_threads.append(threading.get_ident()))
            inputs = dict.fromkeys(mapping.di_names(), False)
            ctrl._io_controller = Mock(is_open=True, mapping=mapping, read_input=inputs.__getitem__)
            ctrl._scheduler = Mock()
            # Drive the real poller and callbacks from a worker with deterministic sample times.
            with patch.object(DiMonitor, "start", DiMonitor._initialize_states):
                ctrl._start_di_poller_if_available()
            poller = ctrl._di_poller
            self.assertIsNotNone(poller)
            self.assertEqual(set(poller.input_names), set(inputs))
            self.addCleanup(ctrl._stop_di_poller)

            def sample_foot_switch():
                for timestamp, pressed in [
                    (1.0, True), (1.01, False),           # contact bounce
                    (2.0, True), (2.1, True), (3.0, True),  # one held press
                    (4.0, False), (4.1, False),          # release
                    (5.0, True), (5.1, True),            # second press
                ]:
                    inputs["foot_switch"] = pressed
                    poller._process_input("foot_switch", timestamp)

            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(sample_foot_switch).result(timeout=3)
            ctrl._submit_trigger_task.assert_not_called()
            self.app.processEvents()
            self.assertEqual(submit_threads, [threading.get_ident()] * 2)
            ctrl._scheduler.release_from_ng_box.assert_not_called()
            for args, kwargs in ctrl._submit_trigger_task.call_args_list:
                self.assertEqual(args, (ctrl._run_trigger,))
                self.assertEqual(kwargs["description"], "foot trigger")

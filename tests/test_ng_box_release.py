import unittest
from unittest.mock import Mock, patch

from devices.di_poller import DiPoller
from devices.io_controller import IoController
from devices.io_mapping import IoMapping
from services.machine_io import inputs
from services.workflow_io import Signals
from services.inspection_scheduler import InspectionScheduler
from services.permission_manager import PermissionManager
from services.run_state import RunState, RunStateMachine


class NgBoxReleaseTests(unittest.TestCase):
    def scheduler(self, enabled=True):
        return InspectionScheduler(RunStateMachine(), PermissionManager("test"), enabled)

    def complete_ng(self, scheduler, timestamp):
        scheduler.on_inspecting_started()
        scheduler.on_aggregating_started()
        with patch("services.inspection_scheduler.time.time", return_value=timestamp):
            scheduler.on_completed(final_ok=False)

    def test_only_edge_after_current_ng_releases_and_next_ng_locks_again(self):
        scheduler = self.scheduler()
        self.assertFalse(scheduler.release_from_ng_box(9))
        self.complete_ng(scheduler, 10)
        self.assertFalse(scheduler.can_accept_trigger().allowed)
        self.assertFalse(scheduler.release_from_ng_box(9))
        self.assertFalse(scheduler.release_from_ng_box(10))
        self.assertTrue(scheduler.release_from_ng_box(11))
        self.assertTrue(scheduler.permission_manager.has_pending_release)
        self.assertTrue(scheduler.can_accept_trigger().allowed)
        self.assertFalse(scheduler.release_from_ng_box(12))
        self.complete_ng(scheduler, 20)
        self.assertFalse(scheduler.release_from_ng_box(11))
        self.assertFalse(scheduler.can_accept_trigger().allowed)
        self.assertTrue(scheduler.release_from_ng_box(21))

    def test_disabled_ng_does_not_require_signal(self):
        scheduler = self.scheduler(False)
        self.complete_ng(scheduler, 10)
        self.assertEqual(scheduler.state, RunState.WaitingTrigger)
        self.assertTrue(scheduler.can_accept_trigger().allowed)
        self.assertFalse(scheduler.release_from_ng_box(11))

    def test_error_lock_can_be_released_by_fresh_edge(self):
        scheduler = self.scheduler()
        with patch("services.inspection_scheduler.time.time", return_value=10):
            scheduler.on_error()
        self.assertFalse(scheduler.release_from_ng_box(9))
        self.assertTrue(scheduler.release_from_ng_box(11))

    def test_initial_high_does_not_emit_edge_and_bounce_is_filtered(self):
        class Io:
            state = True
            def read_input(self, name):
                return self.state
        io = Io()
        poller = DiPoller(io, input_names=["ng_box"], debounce_ms=50)
        events = []
        poller.add_change_callback(events.append)
        poller._initialize_states()
        poller._process_input("ng_box", 1)
        self.assertFalse(events)
        io.state = False
        poller._process_input("ng_box", 2)
        poller._process_input("ng_box", 2.1)
        io.state = True
        poller._process_input("ng_box", 3)
        io.state = False
        poller._process_input("ng_box", 3.01)
        poller._process_input("ng_box", 3.1)
        self.assertEqual([event.edge for event in events], ["falling"])
        io.state = True
        poller._process_input("ng_box", 4)
        poller._process_input("ng_box", 4.1)
        self.assertEqual([event.edge for event in events], ["falling", "rising"])


class MultiInputNgBoxTests(unittest.TestCase):
    def setUp(self):
        self.box = {"channel": [7, 8, 9], "logic": "OR", "active_high": True}
        self.mapping = IoMapping.from_dict({"di": {"foot_switch": 0, "ng_box": self.box}})
        self.board = Mock(is_open=True)
        self.io = IoController(self.board, self.mapping)
        self.board.read_di_word.return_value = 0

    def test_channel_list_round_trip_and_reserved_ownership(self):
        self.assertEqual(self.mapping.to_dict()["di"]["ng_box"], self.box)
        restored = IoMapping.from_dict(self.mapping.to_dict())
        self.assertEqual(restored.di_names(), ["foot_switch", "ng_box"])
        self.assertEqual([cfg.channel for cfg in restored.physical_inputs()], [0, 7, 8, 9])
        restored.panel_labels = {"DI9": {"zh_CN": "第三只入盒传感器"}}
        for key in ("ng_box", "第三只入盒传感器"):
            with self.assertRaisesRegex(ValueError, "系统管理"):
                Signals(restored).resolve(key)
        self.assertEqual(Signals(restored).resolve("foot_switch"), "foot_switch")

    def test_scalar_di2_uses_legacy_read(self):
        mapping = IoMapping.from_dict({"di": {"ng_box": {"channel": 2, "active_high": True}}})
        self.board.read_di_channel.return_value = True
        self.assertTrue(IoController(self.board, mapping).read_input("ng_box"))
        self.board.read_di_channel.assert_called_once_with(2)
        self.assertEqual(mapping.to_dict()["di"]["ng_box"]["channel"], 2)

    def test_or_across_one_word_high_and_low_polarity(self):
        for high in (True, False):
            mapping = IoMapping.from_dict({"di": {"ng_box": dict(self.box, active_high=high)}})
            io = IoController(self.board, mapping)
            for active in range(8):
                self.board.reset_mock()
                self.board.read_di_word.return_value = ((active if high else active ^ 7) << 7) | 4
                self.assertEqual(io.read_input("ng_box"), bool(active))
                self.board.read_di_word.assert_called_once_with()
                self.assertEqual(inputs(io), {"ng_box": bool(active)})
                self.board.read_di_channel.assert_not_called()

    def test_invalid_channels_logic_polarity_and_collisions(self):
        for changes in (dict(channel=[]), dict(channel=[7, 7]), dict(channel=[7, 16]),
                        dict(channel=[-1, 9]), dict(channel=[7, True]), dict(channel=[7, "8"]),
                        dict(logic="AND"), dict(active_high="false")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                IoMapping.from_dict({"di": {"ng_box": dict(self.box, **changes)}})
        for ch in (7, 8, 9):
            with self.assertRaisesRegex(ValueError, "重复映射"):
                IoMapping.from_dict({"di": {"foot_switch": ch, "ng_box": self.box}})
        for kind, key in (("di", "foot_switch"), ("do", "ng_box")):
            with self.assertRaises(ValueError):
                IoMapping.from_dict({kind: {key: self.box}})

    def test_only_fresh_debounced_or_edges_confirm_one_lock(self):
        poller = DiPoller(self.io, input_names=["ng_box"], debounce_ms=50)
        scheduler = InspectionScheduler(RunStateMachine(), PermissionManager("test"))
        attempts = []
        poller.add_rising_callback(lambda e: attempts.append(scheduler.release_from_ng_box(e.timestamp)))
        self.board.read_di_word.return_value = 1 << 7
        poller._initialize_states()
        self.assertTrue(poller.snapshot()["ng_box"])

        def sample(t, *channels):
            self.board.read_di_word.return_value = sum(1 << ch for ch in channels)
            with patch("devices.di_poller.time.time", return_value=t):
                poller._process_input("ng_box", t)

        sample(1, 7)
        sample(2)
        sample(2.1)
        sample(3, 8)
        with patch("services.inspection_scheduler.time.time", return_value=3.02):
            scheduler.on_error()
        sample(3.08, 8)  # Confirmation finished after lock but began before it.
        sample(4, 9)
        sample(4.1, 9)
        self.assertEqual(attempts, [False])
        self.assertEqual(scheduler.state, RunState.LockedByNg)
        sample(5)
        sample(5.1)
        sample(6, 7)
        sample(6.01)
        sample(6.2)
        self.assertEqual(attempts, [False])
        sample(7, 8, 9)
        sample(7.08, 8, 9)
        sample(8, 9)
        sample(8.2, 9)
        self.assertEqual(attempts, [False, True])
        self.assertEqual(scheduler.state, RunState.ReleasedPendingConsume)


if __name__ == "__main__":
    unittest.main()

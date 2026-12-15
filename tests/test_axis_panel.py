import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from application.runtime.axis_panel import AxisPanel
from application.runtime.motion import check_safety_inputs
from devices.io_mapping import IoMapping
from services.machine_io import inputs, load_profile, mapping_path, safety_ready, save_profile, validate_wiring


ROOT = Path(__file__).resolve().parents[1]
STOP_RELEASED, SAFETY_OK, CURTAIN_CLEAR = 1 << 3, 1 << 5, 1 << 6
READY = STOP_RELEASED | SAFETY_OK | CURTAIN_CLEAR


class AxisPanelTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(mapping_path(ROOT, "axis").read_text(encoding="utf8"))
        self.io = Mock(is_open=True, mapping=IoMapping.from_dict(self.data))
        self.runtime = SimpleNamespace(_axis_stop_requested=threading.Event(), logAppended=Mock(),
                                       _panelStart=Mock(), _io_controller=self.io, io_profile="axis",
                                       ngBoxSignalChanged=Mock(), _ngBoxEvent=Mock())
        self.panel = self.runtime._axis_panel = AxisPanel(self.runtime, self.io)
        self.panel.armed = True
        self.values = dict(machine_on=False, machine_off=False, curtain_clear=True,
                           safety_ok=True, article_present=False)

    def use_legacy_reset(self, name="reset_button"):
        di = self.data["di"]
        di[name] = di.pop("safety_ok")
        di["safety_ok"] = di.pop("curtain_clear")
        self.io.mapping = IoMapping.from_dict(self.data)
        self.values.pop("curtain_clear")
        self.values[name] = False

    def poll(self, t, **updates):
        self.values.update(updates)
        self.panel.poll(self.values, t)

    def poll_board(self, t, word):
        self.io.board.read_di_word.return_value = word
        self.panel.poll(inputs(self.io), t)

    def single_panel(self):
        self.data["axis_trigger_mode"] = "start_or_pedal"
        self.io.mapping = IoMapping.from_dict(self.data)
        self.runtime._axis_runtime_workspace = True
        self.panel = self.runtime._axis_panel = AxisPanel(self.runtime, self.io)
        self.panel.armed = True
        self.runtime._panelStart.reset_mock()

    def test_single_requires_explicit_mode_and_independent_safety_feedback(self):
        self.assertFalse(self.panel.single_cycle)
        self.data.pop("axis_trigger_mode", None)
        self.assertEqual(IoMapping.from_dict(self.data).axis_trigger_mode, "start_then_pedal")
        for mode in ("invalid", True, 1, None):
            with self.assertRaises(ValueError):
                IoMapping.from_dict(dict(self.data, axis_trigger_mode=mode))
        self.single_panel()
        self.assertEqual(IoMapping.from_dict(self.io.mapping.to_dict()).axis_trigger_mode, "start_or_pedal")
        for name in ("safety_ok", "curtain_clear", "foot_switch", "machine_on", "machine_off"):
            di = self.data["di"].copy()
            del di[name]
            with self.assertRaises(ValueError):
                IoMapping.from_dict(dict(self.data, di=di))
        for name in ("article_present", "reset_button", "reset_ok"):
            with self.assertRaises(ValueError):
                IoMapping.from_dict(dict(self.data, di={**self.data["di"], name: 10}))

    def test_single_requires_neutral_then_one_fresh_stable_press_after_recovery(self):
        for button in (1, 4):
            for lost in (SAFETY_OK, CURTAIN_CLEAR, STOP_RELEASED, SAFETY_OK | CURTAIN_CLEAR):
                with self.subTest(button=button, lost=lost):
                    self.single_panel()
                    for i, word in enumerate((
                        READY | button, READY | button, READY, READY,
                        READY & ~lost, (READY & ~lost) | button, READY | button, READY | button,
                        READY, READY, READY | 5, READY | 5, READY | button, READY | button,
                    )):
                        self.poll_board(i * .1, word)
                    self.runtime._panelStart.emit.assert_not_called()
                    self.poll_board(2, READY)
                    self.poll_board(2.1, READY)
                    self.poll_board(2.2, READY | button)
                    self.poll_board(2.21, READY)
                    self.runtime._panelStart.emit.assert_not_called()
                    self.poll_board(2.3, READY | button)
                    self.poll_board(2.36, READY | button)
                    self.poll_board(3, READY | button)
                    self.runtime._panelStart.emit.assert_called_once()
                    self.assertEqual(self.panel.pending.source, "foot_switch" if button == 1 else "machine_on")

    def test_single_invalidates_queued_request_and_held_inputs(self):
        for condition in ("di5", "di6", "stop", "manual", "debug", "ng", "disarmed", "busy", "active"):
            with self.subTest(condition=condition):
                self.single_panel()
                self.runtime._permission_manager = SimpleNamespace(is_locked=False)
                self.runtime._submit_trigger_task = Mock()
                self.runtime._busy = self.runtime._manual_motion_active = False
                for i, word in enumerate((READY, READY, READY | 1, READY | 1)):
                    self.poll_board(i * .1, word)
                token = self.panel.pending
                self.assertIsNotNone(token)
                self.runtime._manual_motion_active = condition == "manual"
                self.runtime._axis_runtime_workspace = condition != "debug"
                self.runtime._permission_manager.is_locked = condition == "ng"
                self.runtime._busy = condition == "busy"
                self.panel.active = condition == "active"
                self.panel.armed = condition != "disarmed"
                blocked = READY & ~{"di5": SAFETY_OK, "di6": CURTAIN_CLEAR, "stop": STOP_RELEASED}.get(condition, 0)
                self.poll_board(.4, blocked | 1)
                self.runtime._manual_motion_active = self.runtime._busy = self.panel.active = False
                self.runtime._axis_runtime_workspace = self.panel.armed = True
                self.runtime._permission_manager.is_locked = False
                self.poll_board(.6, READY | 1)
                self.poll_board(.7, READY | 1)
                self.panel.accept(token)
                self.runtime._submit_trigger_task.assert_not_called()
                self.runtime._panelStart.emit.assert_called_once()

    def test_single_rejects_a_delayed_gui_start(self):
        self.single_panel()
        self.runtime._submit_trigger_task = Mock()
        for i, word in enumerate((READY, READY, READY | 4, READY | 4)):
            self.poll_board(i * .1, word)
        token = self.panel.pending
        with patch("application.runtime.axis_panel.time.monotonic", return_value=token.issued_at + 2):
            self.panel.accept(token)
        self.runtime._submit_trigger_task.assert_not_called()
        self.assertIsNone(self.panel.pending)

    def test_panel_wiring_from_power_on_to_pedal_and_stop(self):
        ready = READY
        self.poll_board(0, ready)
        self.assertTrue(self.panel.state.safety)
        self.runtime._panelStart.emit.assert_not_called()
        self.assertFalse(self.panel.state.stop)
        self.assertEqual(self.panel.last_lamps, dict(run_led=False, stop_led=True, reset_led=False))
        self.poll_board(.1, ready)
        self.assertTrue(self.panel.state.safety)
        self.assertFalse(self.panel.last_lamps["reset_led"])
        self.poll_board(.2, ready | (1 << 2))
        self.runtime._panelStart.emit.assert_called_once()
        self.panel.running = self.panel.active = True
        self.poll_board(.3, ready | 1)
        self.poll_board(.36, ready | 1)
        self.assertTrue(self.panel.last_lamps["run_led"])
        self.assertTrue(self.panel._take_inspection_trigger())
        self.poll_board(.5, ready & ~(1 << 3))
        self.assertTrue(self.panel.draining)
        self.poll_board(.6, ready & ~(1 << 6))
        self.assertTrue(self.runtime._axis_stop_requested.is_set())
        self.assertFalse(self.panel.last_lamps["run_led"])

    def test_manual_alarm_reset_needs_fresh_inputs_and_no_intervening_stop(self):
        self.runtime._manual_motion_active = True
        self.runtime._busy = False
        self.poll_board(0, READY)
        initial = check_safety_inputs(self.runtime, manual_reset=True)
        for word in (READY & ~SAFETY_OK, READY & ~CURTAIN_CLEAR, READY & ~STOP_RELEASED,
                     READY | 1, READY | 4):
            self.io.board.read_di_word.return_value = word
            with self.assertRaises((RuntimeError, InterruptedError)):
                check_safety_inputs(self.runtime, manual_reset=True)
        self.poll_board(.1, READY & ~CURTAIN_CLEAR)
        self.poll_board(.2, READY)
        restored = check_safety_inputs(self.runtime, manual_reset=True)
        self.assertNotEqual(initial, restored)
        self.poll_board(.3, READY & ~STOP_RELEASED)
        self.poll_board(.4, READY)
        self.assertNotEqual(restored, check_safety_inputs(self.runtime, manual_reset=True))
        self.panel.active = True
        with self.assertRaisesRegex(RuntimeError, "手动调试"):
            check_safety_inputs(self.runtime, manual_reset=True)

    def test_momentary_reset_lights_blue_without_starting_or_triggering(self):
        self.use_legacy_reset()
        ready = (1 << 3) | (1 << 6)
        reset = 1 << 5
        self.poll_board(0, ready)
        self.poll_board(.1, ready | reset)
        self.assertTrue(self.panel.last_lamps["reset_led"])
        self.poll_board(.2, ready)
        self.assertFalse(self.panel.last_lamps["reset_led"])
        self.assertTrue(self.panel.state.safety)
        self.assertIsNone(self.panel.pending)
        self.runtime._panelStart.emit.assert_not_called()
        self.poll_board(.3, ready | (1 << 2))
        self.runtime._panelStart.emit.assert_called_once()
        self.panel.active = True
        check_safety_inputs(self.runtime)
        self.assertFalse(self.runtime._axis_stop_requested.is_set())
        self.assertFalse(self.panel._take_inspection_trigger())

    def test_feedback_and_curtain_are_independent_and_only_di5_controls_blue(self):
        self.assertEqual(self.io.mapping.get_input("safety_ok").channel, 5)
        self.assertEqual(self.io.mapping.get_input("curtain_clear").channel, 6)
        for high5, high6 in ((True, True), (False, True), (True, False), (False, False)):
            word = STOP_RELEASED | (SAFETY_OK if high5 else 0) | (CURTAIN_CLEAR if high6 else 0)
            with self.subTest(di5=high5, di6=high6):
                self.poll_board(0, word)
                self.assertEqual(self.panel.state.safety, high5 and high6)
                self.assertEqual(self.panel.last_lamps["reset_led"], not high5)
                self.assertFalse(self.panel.last_lamps["run_led"])
                self.assertTrue(self.panel.last_lamps["stop_led"])
        self.assertFalse(safety_ready({"safety_ok": True}))
        self.assertFalse(safety_ready({"curtain_clear": True}))

    def test_restoring_either_signal_never_starts_or_replays_held_start(self):
        start = 1 << 2
        self.poll_board(0, READY | start)
        self.poll_board(.1, READY)
        self.poll_board(.2, READY & ~SAFETY_OK)
        self.poll_board(.3, READY | start)
        self.poll_board(.4, READY | start)
        self.poll_board(.5, READY)
        self.poll_board(.6, (READY & ~CURTAIN_CLEAR) | start)
        self.poll_board(.7, READY | start)
        self.poll_board(.8, READY | start)
        self.runtime._panelStart.emit.assert_not_called()
        self.poll_board(.9, READY)
        self.poll_board(1, READY | start)
        self.runtime._panelStart.emit.assert_called_once()

    def test_di5_or_di6_loss_prevents_motion_and_requires_another_start(self):
        for lost in (SAFETY_OK, CURTAIN_CLEAR):
            with self.subTest(lost=lost):
                self.runtime._axis_stop_requested.clear()
                self.panel.running = self.panel.active = True
                self.poll_board(0, READY)
                check_safety_inputs(self.runtime)
                self.io.board.read_di_word.return_value = READY & ~lost
                with self.assertRaisesRegex(RuntimeError, "安全信号"):
                    check_safety_inputs(self.runtime)
                self.poll_board(.1, READY & ~lost)
                self.assertTrue(self.runtime._axis_stop_requested.is_set())
                self.assertEqual(self.panel.last_lamps["reset_led"], lost == SAFETY_OK)
                self.poll_board(.2, READY)
                self.assertTrue(self.runtime._axis_stop_requested.is_set())
                self.assertFalse(self.panel.last_lamps["run_led"])
                self.runtime._panelStart.emit.assert_not_called()

    def test_losing_feedback_invalidates_a_queued_start(self):
        self.poll_board(0, READY)
        self.poll_board(.1, READY | (1 << 2))
        token = self.panel.pending
        self.assertIsNotNone(token)
        self.poll_board(.2, READY & ~SAFETY_OK)
        self.poll_board(.3, READY)
        self.panel.accept(token)
        self.assertFalse(self.panel.active)
        self.assertIsNone(self.panel.pending)

    def test_reset_cancels_a_queued_start_and_discards_concurrent_pedal(self):
        self.use_legacy_reset()
        self.poll(0, foot_switch=False)
        self.poll(.1, machine_on=True)
        token = self.panel.pending
        self.assertIsNotNone(token)
        self.poll(.2, machine_on=False, reset_button=True)
        self.panel.accept(token)
        self.assertFalse(self.panel.active)
        self.panel.running = True
        self.poll(.3, foot_switch=True)
        self.poll(.4, reset_button=False)
        self.poll(.5)
        self.assertFalse(self.panel._take_inspection_trigger())

    def test_ng_box_event_uses_first_sample_time_and_resets_after_disconnect(self):
        self.poll(0, ng_box=False)
        with patch("application.runtime.axis_panel.time.time", return_value=100):
            self.poll(.1, ng_box=True)
        self.poll(.2)
        event = self.runtime._ngBoxEvent.emit.call_args.args[0]
        self.assertEqual((event.edge, event.timestamp), ("rising", 100))
        self.panel.stop()
        self.poll(.3, ng_box=False)
        self.panel.armed = True
        self.poll(.4, ng_box=True)
        self.poll(.5)
        self.runtime._ngBoxEvent.emit.assert_called_once()

    def test_axis_cabinet_output_ports_and_polarity(self):
        from devices.io_controller import IoController

        board = Mock()
        controller = IoController(board, self.io.mapping)
        controller.set_outputs(dict(tower_red=True, tower_green=False, tower_blue=True,
                                    light_cam1=True, run_led=False, reset_led=True,
                                    buzzer=True, stop_led=False))
        board.set_do_channels.assert_called_once_with({
            0: False, 1: True, 2: False, 3: False, 5: True, 7: False, 8: False, 9: True,
        })

    def test_red_lamp_follows_di3_only_when_stopped_without_inverting_stop_or_ng_box(self):
        from devices.io_controller import IoController

        self.data["stop_led_source"] = "machine_off_raw"
        mapping = IoMapping.from_dict(self.data)
        self.assertEqual(IoMapping.from_dict(mapping.to_dict()).stop_led_source, "machine_off_raw")
        board = Mock()
        self.io = self.panel.io = IoController(board, mapping)
        ready, ng = READY, 1 << 1
        self.poll_board(0, ready)
        self.assertFalse(self.panel.state.stop)
        self.runtime.ngBoxSignalChanged.emit.assert_called_once_with(False)
        board.set_do_channels.assert_called_once_with({5: True, 7: True, 9: False})
        self.panel.active = self.panel.running = True
        self.poll_board(.1, ready | ng)
        self.poll_board(.2, ready | ng)
        self.assertEqual(self.runtime._ngBoxEvent.emit.call_args.args[0].edge, "rising")
        board.set_do_channels.assert_called_with({5: False, 7: True, 9: True})
        self.poll_board(.3, ready & ~STOP_RELEASED)
        self.assertTrue(self.panel.state.stop)
        self.assertTrue(self.panel.draining)
        board.set_do_channels.assert_called_with({5: False, 7: True, 9: True})
        self.panel.running = self.panel.active = False
        self.poll_board(.4, ready & ~STOP_RELEASED)
        board.set_do_channels.assert_called_with({5: True, 7: True, 9: True})
        self.poll_board(.5, ready)
        board.set_do_channels.assert_called_with({5: True, 7: True, 9: False})
        self.assertEqual(board.read_di_word.call_count, 6)
        self.runtime._panelStart.emit.assert_not_called()

    def test_button_box_red_and_green_never_overlap_including_green_flash_gaps(self):
        for mode in ("not_running", "machine_off_raw"):
            self.data["stop_led_source"] = mode
            mapping = IoMapping.from_dict(self.data)
            for high in (False, True):
                self.panel.state.sample(dict(self.values, machine_off=not high), 0, waiting=False)
                for running, draining, now, green in (
                    (False, False, 0, False),
                    (True, False, 1, True),
                    (True, True, 2, True),
                    (True, True, 2.3, False),
                    (False, False, 3, False),
                ):
                    with self.subTest(mode=mode, di3=high, running=running, time=now):
                        lamps = self.panel.state.lamps(running, draining, now, mapping)
                        self.assertEqual(lamps["run_led"], green)
                        self.assertEqual(lamps["stop_led"], not running and (mode == "not_running" or high))
                        self.assertFalse(lamps["run_led"] and lamps["stop_led"])

    def test_red_lamp_uses_mapped_input_level_with_either_polarity(self):
        self.data["stop_led_source"] = "machine_off_raw"
        self.data["di"]["machine_off"] = dict(channel=11, active_high=True)
        self.io.mapping = IoMapping.from_dict(self.data)
        self.poll_board(0, READY)
        self.assertFalse(self.panel.last_lamps["stop_led"])
        self.assertFalse(self.panel.state.stop)
        self.poll_board(.1, (1 << 11) | SAFETY_OK | CURTAIN_CLEAR)
        self.assertTrue(self.panel.last_lamps["stop_led"])
        self.assertTrue(self.panel.state.stop)

    def test_duplicate_io_assignments_and_unknown_lamp_modes_are_rejected(self):
        self.data["wiring_verified"] = True
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "io_mapping_axis.json"
            text = json.dumps(self.data).replace('"run_led":', '"run_led": {"channel": 4}, "run_led":')
            file.write_text(text, encoding="utf-8")
            for load in (validate_wiring, IoMapping.from_json_file):
                with self.assertRaisesRegex(ValueError, "run_led"):
                    load(file)
            self.data["stop_led_source"] = "unknown"
            file.write_text(json.dumps(self.data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stop_led_source"):
                validate_wiring(file)

    def test_legacy_is_default_and_corruption_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "machine_io.json"
            with patch("services.machine_io.profile_path", return_value=file):
                self.assertEqual(load_profile(), "legacy")
                save_profile("axis")
                self.assertEqual(load_profile(), "axis")
                file.write_text("invalid")
                self.assertEqual(load_profile(), "invalid")
                with self.assertRaises(ValueError):
                    mapping_path(ROOT, load_profile())
                save_profile("legacy")
                legacy = IoMapping.from_json_file(mapping_path(ROOT, load_profile()))
                self.assertEqual(legacy.get_input("foot_switch").channel, 0)
                self.assertEqual(legacy.get_output("buzzer").channel, 5)

    def test_unverified_or_conflicting_wiring_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.json"
            for verified, index in [(False, 8), (True, 5), (True, 16)]:
                self.data["wiring_verified"] = verified
                self.data["do"]["buzzer"]["channel"] = index
                file.write_text(json.dumps(self.data))
                with self.assertRaises(ValueError):
                    validate_wiring(file)
            self.data["do"]["buzzer"]["channel"] = 8
            file.write_text(json.dumps(self.data))
            validate_wiring(file)
            di = self.data["di"]
            di["article_present"] = di.pop("foot_switch")
            file.write_text(json.dumps(self.data))
            validate_wiring(file)
            del di["article_present"]
            file.write_text(json.dumps(self.data))
            with self.assertRaisesRegex(ValueError, "检测触发输入"):
                validate_wiring(file)

    def test_axis_requires_independent_ready_and_curtain_or_legacy_reset_wiring(self):
        self.data["wiring_verified"] = True
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "io_mapping_axis.json"
            def write_and_validate():
                file.write_text(json.dumps(self.data), encoding="utf-8")
                validate_wiring(file)
            write_and_validate()
            di = self.data["di"]
            for name in ("safety_ok", "curtain_clear"):
                channel = di.pop(name)
                with self.assertRaises(ValueError):
                    write_and_validate()
                di[name] = channel
            di["curtain_clear"]["channel"] = 5
            with self.assertRaisesRegex(ValueError, "重复"):
                write_and_validate()
            di["curtain_clear"]["channel"] = 6
            di["reset_button"] = dict(channel=4, active_high=True)
            with self.assertRaisesRegex(ValueError, "混用"):
                write_and_validate()
            del di["reset_button"]
            self.use_legacy_reset()
            write_and_validate()
            di["reset_ok"] = di.pop("reset_button")
            write_and_validate()

    def test_cabinet_with_dedicated_feedback_requires_fresh_reset_and_separate_start(self):
        self.use_legacy_reset("reset_ok")
        self.poll(0, reset_ok=True, machine_on=True)
        self.poll(1, machine_on=False)
        self.poll(2, machine_on=True)
        self.runtime._panelStart.emit.assert_not_called()
        self.poll(3, reset_ok=False)
        self.poll(4, reset_ok=True)
        self.runtime._panelStart.emit.assert_not_called()
        self.poll(5, machine_on=False)
        self.poll(6, machine_on=True)
        self.runtime._panelStart.emit.assert_called_once()
        token = self.panel.pending
        self.poll(7, machine_off=True)
        self.panel.accept(token)
        self.assertFalse(self.panel.active)
        self.panel.active = True
        self.poll(8, machine_off=False, reset_ok=False)
        self.assertFalse(self.panel.state.safety)
        self.assertTrue(self.runtime._axis_stop_requested.is_set())

    def test_stop_drains_but_safety_loss_aborts(self):
        self.poll(0)
        self.poll(1)
        self.panel.active = self.panel.inspecting = self.panel.running = True
        self.poll(2, machine_off=True)
        self.assertTrue(self.panel.draining)
        self.assertFalse(self.runtime._axis_stop_requested.is_set())
        self.assertTrue(self.panel.last_lamps["run_led"])
        self.poll(2.3, machine_off=False)
        self.assertFalse(self.panel.last_lamps["run_led"])
        self.assertFalse(self.panel.last_lamps["stop_led"])
        self.poll(3, safety_ok=False)
        self.assertTrue(self.runtime._axis_stop_requested.is_set())
        self.assertTrue(self.panel.last_lamps["stop_led"])
        self.poll(4, safety_ok=True)
        self.assertFalse(self.panel.last_lamps["run_led"])

    def test_article_and_reset_lamp(self):
        self.use_legacy_reset()
        self.poll(0, reset_button=True, article_present=True)
        self.assertTrue(self.panel.last_lamps["reset_led"])
        self.poll(.1, reset_button=False)
        self.assertFalse(self.panel.last_lamps["reset_led"])
        self.assertTrue(self.panel.state.present)
        self.panel.state.consumed = True
        self.poll(.2, article_present=False)
        self.poll(.21, article_present=True)
        self.assertTrue(self.panel.state.consumed)
        self.poll(.3, article_present=False)
        self.poll(.4)
        self.assertFalse(self.panel.state.consumed)

    def test_mapping_polarity_and_direct_safety_read(self):
        self.data["di"]["safety_ok"] = dict(channel=12, active_high=False)
        self.io.mapping = IoMapping.from_dict(self.data)
        self.io.board.read_di_word.return_value = STOP_RELEASED | CURTAIN_CLEAR
        self.panel.poll(inputs(self.io), 0)
        self.panel.active = True
        check_safety_inputs(self.runtime)
        self.io.board.read_di_word.return_value |= 1 << 12
        with self.assertRaises(RuntimeError):
            check_safety_inputs(self.runtime)

    def test_pedal_debounces_and_triggers_once_with_no_article(self):
        self.assertEqual(self.io.mapping.get_input("foot_switch").channel, 0)
        self.io.board.read_di_word.return_value = READY
        self.poll(0, foot_switch=False)
        self.poll(1)
        self.panel.running = True
        self.poll(2, foot_switch=True)
        self.poll(2.01, foot_switch=False)
        self.assertFalse(self.panel._take_inspection_trigger())
        self.poll(2.1, foot_switch=True)
        self.poll(2.16)
        self.assertTrue(self.panel._take_inspection_trigger())
        self.poll(3)
        self.assertFalse(self.panel._take_inspection_trigger())
        self.poll(4, foot_switch=False)
        self.poll(4.06)
        self.poll(5, foot_switch=True)
        self.poll(5.06)
        self.poll(5.1, foot_switch=False)
        self.assertTrue(self.panel._take_inspection_trigger())
        self.assertFalse(self.panel._take_inspection_trigger())

    def test_presses_while_unsafe_stopped_or_busy_are_not_replayed(self):
        self.poll(0, foot_switch=True)
        self.poll(1)
        self.panel.running = True
        self.poll(2)
        self.assertFalse(self.panel.state.pedal_pending)
        cases = [(None, {"safety_ok": False}), (None, {"curtain_clear": False}), (None, {"machine_off": True}),
                 ("inspecting", {}), ("draining", {})]
        for i, (flag, signal) in enumerate(cases):
            with self.subTest(flag=flag, signal=signal):
                start = 3 + i
                self.poll(start, foot_switch=False)
                self.poll(start + .1)
                if flag:
                    setattr(self.panel, flag, True)
                self.poll(start + .2, foot_switch=True, **signal)
                self.poll(start + .3)
                if flag:
                    setattr(self.panel, flag, False)
                self.poll(start + .4, safety_ok=True, curtain_clear=True, machine_off=False)
                self.assertFalse(self.panel.state.pedal_pending)

    def test_trigger_rechecks_stop_and_light_curtain_after_the_pedal_edge(self):
        self.panel.state.pedal_pending = True
        self.io.board.read_di_word.return_value = (1 << 3) | (1 << 5)
        with self.assertRaisesRegex(RuntimeError, "安全信号"):
            self.panel._take_inspection_trigger()
        self.assertFalse(self.panel.state.pedal_pending)
        self.panel.state.pedal_pending = True
        self.io.board.read_di_word.return_value = 1 << 6
        self.assertFalse(self.panel._take_inspection_trigger())
        self.assertTrue(self.panel.draining)

    def test_separately_wired_article_keeps_its_one_shot_trigger(self):
        self.data["di"]["article_present"] = dict(channel=10, active_high=True)
        self.io.mapping = IoMapping.from_dict(self.data)
        self.io.board.read_di_word.return_value = READY | (1 << 10)
        self.poll(0)
        self.poll(1, article_present=True)
        self.poll(1.1)
        self.assertTrue(self.panel._take_inspection_trigger())
        self.assertFalse(self.panel._take_inspection_trigger())

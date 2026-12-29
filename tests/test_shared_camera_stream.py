"""Exercise the real connection and capture path against an in-memory MVS handle."""
import ctypes
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from application.runtime import controller, execution
from infrastructure.camera_settings_store import CameraSettingsStore
from services import camera
from services.inspection_runtime import CameraInspectionOutcome


class SharedCameraTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = CameraSettingsStore(Path(tmp.name) / "camera_settings.json")
        self.store.save_for_role("cam1", "S1", dict(trigger_mode="continuous", exposure_time_us=3000, gain=1))
        self.channels = [
            dict(role=role, physical_role="cam1", exposure_time_us=5000, gain=0,
                 light_output="DO_LIGHT_CAM1", stable_delay_ms=0)
            for role in ("cam1", "cam2", "cam3")
        ]
        self.store.save_capture_config("flexible", self.channels)
        self.handles = []
        sdk = patch.object(camera, "MvCamera", side_effect=self.new_handle)
        sdk.start()
        self.addCleanup(sdk.stop)
        manager = camera.HikCameraManager()
        for index, serial in enumerate(("S1", "S2")):
            manager._camera_info_by_serial[serial] = camera.HikCameraInfo(index, serial, "", "", "", "USB")
            manager._device_info_by_serial[serial] = camera.MV_CC_DEVICE_INFO()
        self.frames = camera.FrameGrabService(manager)
        self.addCleanup(self.frames.close_all)
        self.seen = []
        self.runtime = SimpleNamespace(
            _camera_settings_store=self.store, _frame_grab_service=self.frames,
            _light_controller=Mock(), _tower_light_controller=Mock(), _scheduler=Mock(),
            logAppended=Mock(), _inspect_frame=self.inspect,
        )
        self.runtime._scheduler.begin_precheck.return_value = SimpleNamespace(allowed=True)

    def new_handle(self):
        handle = Mock()
        for name in ("CreateHandle", "OpenDevice", "CloseDevice", "DestroyHandle",
                     "SetEnumValue", "SetEnumValueByString", "SetFloatValue", "SetBoolValue",
                     "StartGrabbing", "StopGrabbing", "SetCommandValue", "FreeImageBuffer", "ClearImageBuffer"):
            getattr(handle, "MV_CC_" + name).return_value = 0
        buf = (ctypes.c_ubyte * 1)()

        def read(frame, timeout):
            number = handle.MV_CC_SetCommandValue.call_count
            buf[0] = number
            frame.pBufAddr = buf
            frame.stFrameInfo.nFrameNum = number
            frame.stFrameInfo.nFrameLen = 1
            frame.stFrameInfo.nWidth = frame.stFrameInfo.nHeight = 1
            return 0

        handle.MV_CC_GetImageBuffer.side_effect = read
        self.handles.append(handle)
        return handle

    def inspect(self, role, frame, *, physical_role):
        self.seen.append((role, physical_role, frame.frame_num, frame.data))
        return CameraInspectionOutcome(role, "OK")

    def connect(self):
        controller._open_runtime_cameras(self.runtime, {"cam1": "S1"})
        return self.frames.get_device("cam1"), self.handles[-1]

    def run_cycle(self):
        with patch.object(execution, "_precheck_for_capture_channels", return_value=(True, "")):
            result = execution._run_single_multi_light_trigger(self.runtime)
        self.assertEqual(result.final_result, "OK", result.camera_outcomes)

    def test_three_positions_two_parts_one_stream_six_distinct_software_triggers(self):
        device, sdk = self.connect()
        self.assertTrue(device.is_grabbing)
        self.assertEqual(device.settings.trigger_mode, "software")
        self.assertEqual((device.settings.exposure_time_us, device.settings.gain), (5000, 0))
        sdk.MV_CC_SetCommandValue.assert_not_called()
        self.run_cycle()
        self.run_cycle()
        sdk.MV_CC_StartGrabbing.assert_called_once_with()
        sdk.MV_CC_StopGrabbing.assert_not_called()
        sdk.MV_CC_ClearImageBuffer.assert_not_called()
        self.assertEqual(sdk.MV_CC_SetFloatValue.call_count, 2)
        self.assertEqual(sdk.MV_CC_SetCommandValue.call_args_list, [call("TriggerSoftware")] * 6)
        self.assertEqual(sdk.MV_CC_FreeImageBuffer.call_count, 6)
        self.assertEqual(self.seen, [(f"cam{(i - 1) % 3 + 1}", "cam1", i, bytes([i])) for i in range(1, 7)])
        self.assertEqual(self.runtime._light_controller.prepare_capture.call_count, 6)
        self.assertEqual(self.runtime._light_controller.finish_capture.call_count, 6)
        logs = [c.args[0] for c in self.runtime.logAppended.emit.call_args_list
                if c.args[0].startswith("[capture-stage]")]
        self.assertEqual(len(logs), 6)
        self.assertTrue(all("setup=reused" in line and "grab_ms=" in line for line in logs))
        self.frames.close_all()
        sdk.MV_CC_StopGrabbing.assert_called_once_with()

    def test_next_capture_reuses_sdk_buffer_while_previous_frame_is_being_inspected(self):
        _, sdk = self.connect()
        second_received = threading.Event()
        first_started = threading.Event()
        read = sdk.MV_CC_GetImageBuffer.side_effect
        def capture(frame, timeout):
            if sdk.MV_CC_SetCommandValue.call_count == 2:
                self.assertTrue(first_started.wait(2))
                result = read(frame, timeout)
                second_received.set()
                return result
            return read(frame, timeout)
        def inspect(role, frame, *, physical_role):
            if role == "cam1":
                first_started.set()
                self.assertTrue(second_received.wait(2))
            return self.inspect(role, frame, physical_role=physical_role)
        sdk.MV_CC_GetImageBuffer.side_effect = capture
        self.runtime._inspect_frame = inspect
        self.run_cycle()
        self.assertEqual(self.seen, [(f"cam{i}", "cam1", i, bytes([i])) for i in (1, 2, 3)])

    def test_different_channel_settings_reconfigure_only_at_transitions(self):
        self.channels[1].update(exposure_time_us=8000, gain=2)
        self.channels[2].update(exposure_time_us=8000, gain=2)
        self.store.save_capture_config("flexible", self.channels)
        _, sdk = self.connect()
        self.run_cycle()
        self.assertEqual(sdk.MV_CC_StopGrabbing.call_count, 1)
        self.assertEqual(sdk.MV_CC_StartGrabbing.call_count, 2)
        self.assertEqual(sdk.MV_CC_SetFloatValue.call_args_list, [
            call("ExposureTime", 5000), call("Gain", 0), call("ExposureTime", 8000), call("Gain", 2)])
        self.run_cycle()
        self.assertEqual(sdk.MV_CC_StopGrabbing.call_count, 3)
        self.assertEqual(sdk.MV_CC_SetCommandValue.call_count, 6)

    def test_nonshared_device_is_not_prestarted_or_reused(self):
        self.channels[2]["physical_role"] = "cam2"
        self.store.save_capture_config("flexible", self.channels)
        controller._open_runtime_cameras(self.runtime, {"cam1": "S1", "cam2": "S2"})
        shared, single = self.handles
        single.MV_CC_StartGrabbing.assert_not_called()
        self.run_cycle()
        self.assertEqual([s[1:3] for s in self.seen], [("cam1", 1), ("cam1", 2), ("cam2", 1)])
        shared.MV_CC_StartGrabbing.assert_called_once_with()
        single.MV_CC_StartGrabbing.assert_called_once_with()

    def test_preview_and_reconnect_do_not_reuse_another_mode_or_handle(self):
        device, sdk = self.connect()
        settings = device.settings
        device.set_trigger_mode("continuous")
        self.assertFalse(device.prepare_software_capture(settings))
        self.assertEqual(device.settings.trigger_mode, "software")
        new_device, new_sdk = self.connect()
        sdk.MV_CC_CloseDevice.assert_called_once_with()
        self.assertIsNot(device, new_device)
        new_sdk.MV_CC_StartGrabbing.assert_called_once_with()
        self.run_cycle()
        new_sdk.MV_CC_StopGrabbing.assert_not_called()

    def test_partial_write_never_counts_as_a_successful_configuration(self):
        device, sdk = self.connect()
        settings = replace(device.settings, gain=5)
        sdk.MV_CC_SetFloatValue.return_value = 1
        with self.assertRaises(camera.HikCameraError):
            device.prepare_software_capture(settings)
        sdk.MV_CC_SetFloatValue.return_value = 0
        self.assertFalse(device.prepare_software_capture(settings))
        self.assertTrue(device.prepare_software_capture(settings))
        self.assertEqual(sdk.MV_CC_StopGrabbing.call_count, 2)

    def test_same_exposure_different_digital_shift_applies_new_settings(self):
        device, sdk = self.connect()
        self.store.save_for_role("cam1", "S1", dict(digital_shift_enable=True, digital_shift=2))
        self.run_cycle()
        self.assertEqual(device.settings.digital_shift, 2)
        sdk.MV_CC_StopGrabbing.assert_called_once_with()
        self.assertIn(call("DigitalShift", 2), sdk.MV_CC_SetFloatValue.call_args_list)

    def test_failed_buffer_cleanup_cannot_trigger_another_shot(self):
        device, sdk = self.connect()
        sdk.MV_CC_SetCommandValue.return_value = 1
        with self.assertRaises(camera.HikCameraError):
            device.capture_one_frame()
        sdk.MV_CC_ClearImageBuffer.return_value = 1
        with self.assertRaises(camera.HikCameraError):
            device.prepare_software_capture(device.settings)
        sdk.MV_CC_ClearImageBuffer.return_value = 0
        self.assertFalse(device.prepare_software_capture(device.settings))
        self.assertTrue(device.prepare_software_capture(device.settings))
        self.assertEqual(sdk.MV_CC_ClearImageBuffer.call_count, 2)
        sdk.MV_CC_SetCommandValue.assert_called_once_with("TriggerSoftware")

    def test_timeout_invalidates_stream_without_replaying_trigger(self):
        device, sdk = self.connect()
        sdk.MV_CC_GetImageBuffer.side_effect = None
        sdk.MV_CC_GetImageBuffer.return_value = 1
        with self.assertRaises(camera.HikCameraError):
            device.capture_one_frame()
        sdk.MV_CC_SetCommandValue.assert_called_once_with("TriggerSoftware")
        self.assertFalse(device.prepare_software_capture(device.settings))
        sdk.MV_CC_StopGrabbing.assert_called_once_with()
        self.assertEqual(sdk.MV_CC_StartGrabbing.call_count, 2)
        sdk.MV_CC_ClearImageBuffer.assert_called_once_with()
        sdk.MV_CC_SetCommandValue.assert_called_once_with("TriggerSoftware")

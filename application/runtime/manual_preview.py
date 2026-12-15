"""Use runtime cameras for teaching without running an inspection."""
from dataclasses import replace
from time import monotonic

from common.camera_roles import CAMERA_ROLES, camera_index_for_role
from infrastructure.camera_settings_store import hik_settings_kwargs_from_mapping, light_source_mode_from_mapping
from services.camera import FrameGrabService, HikCameraManager, HikCameraSettings
from .capture_channels import light_output_index, physical_connected_bindings, runtime_capture_plan


def connect_preview_camera(camera, store, role, serial, *, debug=False, channel=None, restore=None):
    """Open one camera for a preview without replacing unrelated physical bindings."""
    saved = dict(store.load_for_role(role, serial=serial) or {})
    if debug and channel:
        saved.update(exposure_time_us=float(channel.get("exposure_time_us", 5000.0) or 5000.0),
                     gain=float(channel.get("gain", 0.0) or 0.0), light_source_mode="board_io")
    trigger = {"default_trigger_mode": "continuous"} if debug else {"force_trigger_mode": "software"}
    settings = HikCameraSettings(**hik_settings_kwargs_from_mapping(saved, **trigger))
    if restore is not None and restore[0] == role:
        settings = restore[2]
    if camera is None:
        camera = FrameGrabService(HikCameraManager())
    try:
        camera.connect_role("debug" if debug else role, serial, settings=settings)
    except Exception:
        if not camera.roles():
            camera.manager.close()
        raise
    return camera, light_source_mode_from_mapping(saved)


class ManualPreview:
    """One serial worker owns the temporary exposure and the light it switches on."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.plan = runtime_capture_plan(runtime, configured_roles=CAMERA_ROLES)
        self.restore = None
        self.refresh_cameras()
        self.io = getattr(runtime, "_io_controller", None)
        self.shared_light = getattr(runtime, "io_profile", None) == "axis"
        self.lit = None
        self.stable_at = 0

    def refresh_cameras(self):
        self.camera = getattr(self.runtime, "_frame_grab_service", None)
        self.connected = physical_connected_bindings(self.runtime)
        if self.restore is not None:
            role, device, _ = self.restore
            if role not in self.connected or self.camera.get_device(role) is not device:
                # Reopening retired this handle, even if the new open failed.
                self.restore = None

    def attach_camera(self, role, camera, light_mode):
        """Publish a successful first connection only after the SDK has opened it."""
        runtime = self.runtime
        if self.camera is None:
            try:
                if not runtime._rebuild_runner(frame_grab_service=camera):
                    raise RuntimeError("运行服务不可用")
            except Exception:
                camera.manager.close()
                raise
        runtime._light_controller.set_camera_light_mode(camera_index_for_role(role), light_mode)
        if runtime._di_poller is None and self.io is not None and self.io.is_open:
            runtime._start_di_poller_if_available()

    def light_index(self, channel):
        if self.shared_light:
            return 1
        if self.plan.uses_channel_mapping:
            return light_output_index(channel.to_mapping())
        return camera_index_for_role(channel.physical_role)

    def light_port(self, channel):
        if not channel or self.io is None or not self.io.is_open:
            return None
        try:
            return self.io.mapping.get_output(f"light_cam{self.light_index(channel)}").channel
        except KeyError:
            return None

    def turn_on(self, channel):
        if self.light_port(channel) is None:
            raise RuntimeError("I/O 未连接或未配置该通道的光源")
        # Remember the output even if the board write loses its acknowledgement.
        self.lit = self.light_index(channel)
        self.io.set_camera_light(self.lit, True)
        self.stable_at = monotonic() + channel.stable_delay_ms / 1000

    def turn_off(self):
        if self.lit is not None:
            self.io.set_camera_light(self.lit, False)
            self.lit = None
            self.stable_at = 0

    def grab(self, channel):
        role = channel.physical_role
        if self.plan.uses_channel_mapping and self.restore is None:
            device = self.camera.get_device(role)
            original = device.settings
            settings = replace(original, exposure_time_us=channel.exposure_time_us, gain=channel.gain)
            if settings != original:
                self.restore = (role, device, original)
                device.apply_settings(settings)
        return self.camera.capture_once(role, timeout_ms=1000)

    def release(self):
        try:
            self.turn_off()
        finally:
            if self.restore is not None:
                _, device, original = self.restore
                device.apply_settings(original)
                self.restore = None

"""Machine-wide wiring selection. Changes take effect on the next launch."""
import json
from pathlib import Path

from common.app_paths import writable_embedding_test_root
from common.safe_io import atomic_write_json
from devices.io_mapping import IoMapping, business_to_level, level_to_business, parse_mapping_json


def profile_path():
    return writable_embedding_test_root(__file__) / "config" / "machine_io.json"


def load_profile():
    path = profile_path()
    if not path.exists():
        return "legacy"
    try:
        profile = json.loads(path.read_text(encoding="utf-8-sig"))["profile"]
        if profile in ("legacy", "axis"):
            return profile
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "invalid"


def save_profile(profile):
    if profile not in ("legacy", "axis"):
        raise ValueError("请选择设备类型")
    atomic_write_json(profile_path(), {"profile": profile})


def mapping_path(root, profile):
    names = {"legacy": "io_mapping.json", "axis": "io_mapping_axis.json"}
    if profile not in names:
        raise ValueError("设备接线配置无效，请核对 config/machine_io.json 并重启")
    return Path(root) / "config" / "defaults" / names[profile]


def validate_wiring(path):
    data = parse_mapping_json(path.read_bytes())
    required = {"di": {"machine_on", "machine_off", "safety_ok"},
                "do": {"tower_red", "tower_green", "tower_blue", "light_cam1",
                       "run_led", "reset_led", "buzzer", "stop_led"}}
    for kind, keys in required.items():
        entries = data[kind]
        if not isinstance(entries, dict):
            raise ValueError(f"双轴 {kind} 配置格式错误")
        if not keys.issubset(entries):
            raise ValueError(f"双轴 {kind} 缺少点位 {sorted(keys.difference(entries))}")
        if kind == "di":
            legacy_reset = {"reset_button", "reset_ok"}.intersection(entries)
            if "curtain_clear" in entries and legacy_reset:
                raise ValueError("双轴独立光栅配置不能与旧版复位输入混用")
            if "curtain_clear" not in entries and not legacy_reset:
                raise ValueError("双轴缺少独立光栅输入 curtain_clear 或旧版复位输入")
        if kind == "di" and not {"foot_switch", "article_present"}.intersection(entries):
            raise ValueError("双轴缺少检测触发输入，请配置脚踏或工件在位信号")
        used = set()
        for name, item in entries.items():
            index = item["channel"]
            if (type(index) is not int or not 0 <= index < 16 or index in used
                    or type(item.get("active_high")) is not bool):
                raise ValueError(f"双轴 {kind} 点位重复或配置错误 {name}")
            used.add(index)
    IoMapping.from_dict(data)
    if data.get("wiring_verified") is not True:
        raise ValueError("请核对 io_mapping_axis.json 点位和有效电平后设置 wiring_verified 为 true")


def inputs(io):
    word = io.board.read_di_word()
    result = {}
    for name in io.mapping.di_names():
        cfg = io.mapping.get_input(name)
        result[name] = level_to_business(word & (1 << cfg.channel), cfg.active_high)
    return result


def safety_ready(values):
    if not values.get("safety_ok", False):
        return False
    if "curtain_clear" in values:
        # The relay and the light curtain are independent maintained inputs.
        return values["curtain_clear"]
    # Older maps called the curtain safety_ok and specified a separate reset input.
    if "reset_ok" in values:
        return values["reset_ok"]
    return "reset_button" in values


class SingleCycleTrigger:
    """One new command only after both controls have been released while eligible."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.level = None
        self.changed_at = None
        self.released = False

    def sample(self, values, now, *, eligible):
        green, pedal = values.get("machine_on"), values.get("foot_switch")
        if not eligible or green is None or pedal is None or (green and pedal):
            self.reset()
            return None
        level = "machine_on" if green else "foot_switch" if pedal else None
        if self.changed_at is None or self.level != level:
            if self.level and level:
                self.released = False
            self.level = level
            self.changed_at = now
            return None
        if now - self.changed_at < 0.05:
            return None
        if level is None:
            self.released = True
        elif self.released:
            self.reset()
            return level
        return None


class PanelState:
    """Sampled by one poller. Never infer a button press from a high power-on level."""
    def __init__(self):
        self.previous = None
        self.feedback_confirmed = False
        self.consumed = False
        self.present = False
        self.stop = True
        self.safety = False
        self.changed_at = 0.0
        self.pedal_changed_at = 0.0
        self.pedal_released = False
        self.pedal_pending = False

    def sample(self, values, now, *, waiting):
        first = self.previous is None
        old = self.previous or values
        self.previous = values.copy()
        resetting = values.get("reset_button", False)
        self.safety = safety_ready(values)
        if "reset_ok" in values:
            if not values["reset_ok"]:
                self.feedback_confirmed = False
            elif not old["reset_ok"] or (resetting and not old.get("reset_button")):
                self.feedback_confirmed = True
            self.safety = self.safety and self.feedback_confirmed
        self.stop = values["machine_off"]
        article = values.get("article_present", False)
        if article != old.get("article_present", False) or first:
            self.changed_at = now
        self.present = article and now - self.changed_at >= 0.05
        if not article and now - self.changed_at >= 0.05:
            self.consumed = False

        pressed = values.get("foot_switch", False)
        if first or pressed != old.get("foot_switch", False):
            self.pedal_changed_at = now
        accept_pedal = waiting and self.safety and not self.stop and not resetting
        if not accept_pedal:
            self.pedal_pending = False
            if pressed:
                self.pedal_released = False
        if now - self.pedal_changed_at >= 0.05:
            if not pressed:
                self.pedal_released = True
            elif accept_pedal and self.pedal_released:
                self.pedal_pending = True
                self.pedal_released = False
        return values["machine_on"] and not old["machine_on"] and not self.stop and not resetting

    def stop_lamp(self, mapping, running):
        # Keep the red lamp off throughout a run, including the dark phase of a flashing green lamp.
        if running:
            return False
        if mapping.stop_led_source == "machine_off_raw" and self.previous is not None:
            # Recover the original input level from the same sample used for stopping.
            # The output driver applies stop_led's own polarity separately.
            return business_to_level(self.previous["machine_off"], mapping.get_input("machine_off").active_high)
        return True

    def lamps(self, running, draining, now, mapping):
        values = self.previous or {}
        if "curtain_clear" in values:
            reset_led = not values.get("safety_ok", False)
        else:
            reset_led = values.get("reset_button", "reset_ok" in values and not self.feedback_confirmed)
        return dict(run_led=running and (not draining or int(now * 4) % 2 == 0),
                    stop_led=self.stop_lamp(mapping, running),
                    reset_led=bool(reset_led))

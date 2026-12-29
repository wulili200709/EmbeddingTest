from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IoChannelConfig:
    name: str
    channel: int
    active_high: bool = True
    extra_channels: tuple[int, ...] = ()

    @property
    def channels(self) -> tuple[int, ...]:
        return (self.channel, *self.extra_channels)

    def active_from_word(self, word: int) -> bool:
        # Apply polarity to each contact before OR, including active-low sensors.
        return any(level_to_business(bool(word & (1 << ch)), self.active_high) for ch in self.channels)

    def to_dict(self) -> dict[str, Any]:
        if self.extra_channels:
            return {"channel": list(self.channels), "logic": "OR", "active_high": self.active_high}
        return {"channel": self.channel, "active_high": self.active_high}


def business_to_level(on: bool, active_high: bool) -> bool:
    return bool(on) if active_high else not bool(on)


def level_to_business(level: bool, active_high: bool) -> bool:
    return bool(level) if active_high else not bool(level)


def parse_mapping_json(source: bytes) -> dict[str, Any]:
    """Reject duplicate assignments before JSON decoding can discard an earlier channel."""
    def unique_fields(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"I/O 映射字段 {key} 重复，请为每个用途只保留一个点位")
            fields[key] = value
        return fields

    data = json.loads(source, object_pairs_hook=unique_fields)
    if not isinstance(data, dict):
        raise ValueError("I/O 映射文件格式错误")
    return data


class IoMapping:
    """Business-name to physical DI/DO channel mapping."""

    def __init__(
        self,
        *,
        di: dict[str, IoChannelConfig] | None = None,
        do: dict[str, IoChannelConfig] | None = None,
        stop_led_source: str = "not_running",
        axis_trigger_mode: str = "start_then_pedal",
    ) -> None:
        self.panel_labels: dict[str, dict[str, str]] = {}
        self._di = dict(di or {})
        self._do = dict(do or {})
        if stop_led_source not in ("not_running", "machine_off_raw"):
            raise ValueError("stop_led_source 仅支持 not_running 或 machine_off_raw")
        if stop_led_source == "machine_off_raw" and ("machine_off" not in self._di or "stop_led" not in self._do):
            raise ValueError("红灯跟随停止输入需要同时配置 machine_off 和 stop_led")
        self.stop_led_source = stop_led_source
        if axis_trigger_mode not in ("start_then_pedal", "start_or_pedal"):
            raise ValueError("axis_trigger_mode 仅支持 start_then_pedal 或 start_or_pedal")
        if axis_trigger_mode == "start_or_pedal":
            required = {"foot_switch", "machine_on", "machine_off", "safety_ok", "curtain_clear"}
            if not required.issubset(self._di) or {"reset_button", "reset_ok", "article_present"}.intersection(self._di):
                raise ValueError("单件模式需要独立的启动、停止、脚踏、安全反馈和光栅输入，不支持工件自动触发或旧版复位接线")
        self.axis_trigger_mode = axis_trigger_mode

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IoMapping":
        labels = data.get("panel_labels", {})
        if "di" not in data and "do" not in data:
            data = cls._from_legacy_project_config(data)
        di_data = data.get("di", {})
        do_data = data.get("do", {})
        if not isinstance(di_data, dict) or not isinstance(do_data, dict):
            raise ValueError("io mapping requires dict fields: 'di' and 'do'")
        di = {name: cls._parse_channel_config(name, item, default_active_high=True, allow_or=name == "ng_box")
              for name, item in di_data.items()}
        box = di.get("ng_box")
        if box:
            for name, cfg in di.items():
                if name != "ng_box" and cfg.channel in box.channels:
                    raise ValueError(f"NG 盒 DI{cfg.channel} 与 {name} 重复映射，请核对输入点位")
        do = {name: cls._parse_channel_config(name, item, default_active_high=True) for name, item in do_data.items()}
        mapping = cls(di=di, do=do, stop_led_source=data.get("stop_led_source", "not_running"),
                      axis_trigger_mode=data.get("axis_trigger_mode", "start_then_pedal"))
        # Cabinet labels describe terminals, independently of runtime signal assignments.
        if isinstance(labels, dict):
            mapping.panel_labels = {port: label for port, label in labels.items() if isinstance(label, dict)}
        return mapping

    @classmethod
    def from_json_file(cls, path: str | Path) -> "IoMapping":
        return cls.from_dict(parse_mapping_json(Path(path).read_bytes()))

    @classmethod
    def default_debug_mapping(cls) -> "IoMapping":
        return cls.from_dict(
            {
                "di": {
                    "foot_switch": {"channel": 0, "active_high": True},
                    "ng_box": {"channel": 2, "active_high": True},
                },
                "do": {
                    "tower_red": {"channel": 0, "active_high": True},
                    "tower_green": {"channel": 1, "active_high": True},
                    "tower_blue": {"channel": 2, "active_high": True},
                    # Light polarity is still site-specific; active_high here is just a default.
                    "light_cam1": {"channel": 3, "active_high": False},
                    "light_cam2": {"channel": 4, "active_high": False},
                    "light_cam3": {"channel": 6, "active_high": False},
                    "buzzer": {"channel": 5, "active_high": False},
                    "reserved_out_2": {"channel": 7, "active_high": False},
                },
            }
        )

    @staticmethod
    def _parse_channel_config(name: str, item: Any, default_active_high: bool, *,
                              allow_or: bool = False) -> IoChannelConfig:
        if isinstance(item, int):
            return IoChannelConfig(name=name, channel=int(item), active_high=default_active_high)
        if not isinstance(item, dict):
            raise ValueError(f"invalid channel config for '{name}': {item!r}")
        if "channel" not in item:
            raise ValueError(f"missing 'channel' for '{name}'")
        active_high = item.get("active_high", default_active_high)
        channel = item["channel"]
        if "logic" in item and (not allow_or or item["logic"] != "OR"):
            raise ValueError(f"仅 ng_box 输入支持 OR 逻辑，请核对 {name}")
        if isinstance(channel, list):
            if not allow_or:
                raise ValueError(f"仅 NG 盒输入 ng_box 支持多点位，请核对 {name}")
            if not channel or any(type(ch) is not int or not 0 <= ch <= 15 for ch in channel):
                raise ValueError("ng_box 的 channel 应为非空点位列表，点位须为 0 到 15 的整数")
            if len(set(channel)) != len(channel):
                raise ValueError("ng_box 输入点位不能重复")
            if type(active_high) is not bool:
                raise ValueError("ng_box 的 active_high 须为 true 或 false")
            return IoChannelConfig(name, channel[0], active_high, tuple(channel[1:]))
        return IoChannelConfig(name=name, channel=int(channel), active_high=bool(active_high))

    @classmethod
    def _from_legacy_project_config(cls, data: dict[str, Any]) -> dict[str, Any]:
        if "foot_switch_di" not in data:
            raise ValueError("io mapping requires dict fields: 'di' and 'do'")
        return {
            "di": {
                "foot_switch": {
                    "channel": cls._parse_channel_ref(data["foot_switch_di"], prefix="DI"),
                    "active_high": True,
                },
            },
            "do": {
                "tower_red": cls._normalize_legacy_output(data.get("tower_red"), default_channel=0),
                "tower_green": cls._normalize_legacy_output(data.get("tower_green"), default_channel=1),
                "tower_blue": cls._normalize_legacy_output(data.get("tower_blue"), default_channel=2),
                "light_cam1": cls._normalize_legacy_output(data.get("light_cam1"), default_channel=3),
                "light_cam2": cls._normalize_legacy_output(data.get("light_cam2"), default_channel=4),
                "light_cam3": cls._normalize_legacy_output(data.get("light_cam3"), default_channel=6),
                "buzzer": cls._normalize_legacy_output(data.get("buzzer"), default_channel=5),
            },
        }

    @classmethod
    def _normalize_legacy_output(cls, item: Any, *, default_channel: int) -> dict[str, Any]:
        if item is None:
            return {"channel": default_channel, "active_high": True}
        if isinstance(item, dict):
            channel_ref = item.get("channel", default_channel)
            return {
                "channel": cls._parse_channel_ref(channel_ref, prefix="DO"),
                "active_high": bool(item.get("active_high", True)),
            }
        return {
            "channel": cls._parse_channel_ref(item, prefix="DO"),
            "active_high": True,
        }

    @staticmethod
    def _parse_channel_ref(value: Any, *, prefix: str) -> int:
        if isinstance(value, int):
            return int(value)
        text = str(value).strip().upper()
        if text.startswith(prefix):
            text = text[len(prefix):]
        return int(text)

    def di_names(self) -> list[str]:
        return list(self._di.keys())

    def physical_inputs(self) -> list[IoChannelConfig]:
        """One row per DI terminal for wiring and debugging views."""
        return [IoChannelConfig(cfg.name, ch, cfg.active_high)
                for cfg in self._di.values() for ch in cfg.channels]

    def do_names(self) -> list[str]:
        return list(self._do.keys())

    def get_input(self, name: str) -> IoChannelConfig:
        try:
            return self._di[name]
        except KeyError as exc:
            raise KeyError(f"unknown DI mapping: {name}") from exc

    def get_output(self, name: str) -> IoChannelConfig:
        try:
            return self._do[name]
        except KeyError as exc:
            raise KeyError(f"unknown DO mapping: {name}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            **({"axis_trigger_mode": self.axis_trigger_mode} if self.axis_trigger_mode != "start_then_pedal" else {}),
            **({"stop_led_source": self.stop_led_source} if self.stop_led_source != "not_running" else {}),
            **({"panel_labels": self.panel_labels} if self.panel_labels else {}),
            "di": {name: cfg.to_dict() for name, cfg in self._di.items()},
            "do": {name: cfg.to_dict() for name, cfg in self._do.items()},
        }

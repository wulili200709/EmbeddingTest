"""Debug DI/DO workflow helpers for ToolPage."""

from __future__ import annotations

from PySide6 import QtWidgets

from ui.i18n import language_code, tr

_DEBUG_IO_NAME_LABELS = {
    "ng_box": ("debug.io_name.ng_box", "NG_BOX"),
    "foot_switch": ("debug.io_name.foot_switch", "DI_FOOT_SWITCH"),
    "reject_signal": ("debug.io_name.reject_signal", "DI_REJECT_SIGNAL"),
    "reserved_in_1": ("debug.io_name.reserved_in_1", "DI_RESERVED_1"),
    "reserved_in_2": ("debug.io_name.reserved_in_2", "DI_RESERVED_2"),
    "tower_red": ("debug.io_name.tower_red", "DO_TOWER_RED"),
    "tower_green": ("debug.io_name.tower_green", "DO_TOWER_GREEN"),
    "tower_blue": ("debug.io_name.tower_blue", "DO_TOWER_BLUE"),
    "light_cam1": ("debug.io_name.light_cam1", "DO_LIGHT_CAM1"),
    "light_cam2": ("debug.io_name.light_cam2", "DO_LIGHT_CAM2"),
    "light_cam3": ("debug.io_name.light_cam3", "DO_LIGHT_CAM3"),
    "buzzer": ("debug.io_name.buzzer", "DO_BUZZER"),
    "reserved_out_1": ("debug.io_name.reserved_out_1", "DO_RESERVED_1"),
    "reserved_out_2": ("debug.io_name.reserved_out_2", "DO_RESERVED_2"),
    "machine_on": ("debug.io_name.machine_on", "DI_MACHINE_ON"),
    "machine_off": ("debug.io_name.machine_off", "DI_MACHINE_OFF"),
    "reset_button": ("debug.io_name.reset_button", "DI_RESET_BUTTON"),
    "reset_ok": ("debug.io_name.reset_ok", "DI_RESET_OK"),
    "safety_ok": ("debug.io_name.safety_ok", "DI_SAFETY_OK"),
    "curtain_clear": ("debug.io_name.curtain_clear", "DI_CURTAIN_CLEAR"),
    "article_present": ("debug.io_name.article_present", "DI_ARTICLE_PRESENT"),
    "run_led": ("debug.io_name.run_led", "DO_RUN_LED"),
    "stop_led": ("debug.io_name.stop_led", "DO_STOP_LED"),
    "reset_led": ("debug.io_name.reset_led", "DO_RESET_LED"),
}

_PANEL_LAMPS = {"run_led", "stop_led", "reset_led"}


def _lamp_panel(owner):
    if not owner.io_debug_page.isVisible() or not getattr(owner, "_debug_io_uses_runtime_controller", False):
        return None
    allowed = getattr(owner.window(), "_has_permission", None)
    if callable(allowed) and not allowed("io.debug"):
        return None
    panel = getattr(owner.runtime_controller(), "_axis_panel", None)
    if panel is not None and panel.io is owner._debug_io_controller:
        return panel
    return None


def finish_lamp_test(owner, *, refresh=False):
    panel = getattr(owner, "_debug_lamp_panel", None)
    owner._debug_lamp_panel = None
    if panel is not None:
        panel.end_lamp_test()
    if refresh:
        owner._refresh_debug_io_snapshot()


def _debug_io_channel_maps(mapping):
    if mapping is None:
        return {}, {}
    return ({cfg.channel: (cfg.name, cfg) for cfg in (mapping.get_input(n) for n in mapping.di_names())},
            {cfg.channel: (cfg.name, cfg) for cfg in (mapping.get_output(n) for n in mapping.do_names())})


def _default_channel_title(name):
    return tr(_DEBUG_IO_NAME_LABELS[name][0]) if name in _DEBUG_IO_NAME_LABELS else name


def _render_channels(self, mapping, di_word=None, do_word=None):
    di_map, do_map = _debug_io_channel_maps(mapping)
    labels = getattr(mapping, "panel_labels", {})
    # The axis cabinet mirrors physical input LEDs, regardless of any custom captions.
    cabinet = mapping is not None and {"machine_on", "machine_off", "safety_ok"}.issubset(mapping.di_names())
    panel = _lamp_panel(self) if cabinet and do_word is not None else None
    previous_panel = getattr(self, "_debug_lamp_panel", None)
    if previous_panel is not None and previous_panel is not panel:
        finish_lamp_test(self)
    lamp_status = panel.lamp_test_status() if panel is not None else None
    lamp_hint = tr("debug.lamp_test." + lamp_status) if lamp_status else ""
    self.lbl_debug_lamp_status.setText(lamp_hint)
    self.lbl_debug_lamp_status.setVisible(bool(lamp_hint))
    self.btn_debug_lamp_auto.setVisible(lamp_status == "manual")
    self._debug_output_buttons.clear()
    for prefix, channels, word, controls, hints in (
        ("DI", di_map, di_word, self._debug_di_indicators, self._debug_di_hints),
        ("DO", do_map, do_word, self._debug_do_channel_buttons, self._debug_do_hints),
    ):
        for channel, control in controls.items():
            name, cfg = channels.get(channel, ("", None))
            raw = None if word is None else bool(word & (1 << channel))
            active = raw is not None and (raw if cfg is None or cfg.active_high else not raw)
            label = labels.get(f"{prefix}{channel}", {}).get(language_code())
            title = label or _default_channel_title(name) or tr("debug.unmapped" if mapping is not None else "debug.io_not_sampled")
            level = ("HIGH" if raw else "LOW") if raw is not None else "—"
            hint = hints[channel]
            hint.setText(f"{title}\n{level}")
            details = [f"{prefix}_{channel}  {title}", tr("debug.io_raw", level=level)]
            if cfg is not None:
                details.extend((tr("debug.io_assignment", name=name),
                                tr("debug.io_active", level="HIGH" if cfg.active_high else "LOW")))
                if prefix == "DO" and name == "stop_led" and mapping.stop_led_source == "machine_off_raw":
                    details.append(tr("debug.io_stop_led_follow", channel=mapping.get_input("machine_off").channel))
                if prefix == "DO" and name == "reset_led" and "curtain_clear" in mapping.di_names() and cabinet:
                    details.append(tr("debug.io_reset_led_feedback", channel=mapping.get_input("safety_ok").channel))
            elif mapping is not None:
                details.append(tr("debug.unmapped"))
            if prefix == "DI":
                # Match the cabinet's input LEDs even for the normally lit stop contact.
                lit = raw if cabinet else active
                color = "#2fbf71" if lit else "#7a7a7a" if raw is not None else "#404040"
                control.setStyleSheet(f"background:{color};border:1px solid #999;border-radius:11px;")
            else:
                writable = cfg is not None
                if name in _PANEL_LAMPS:
                    writable = lamp_status in ("auto", "manual")
                    if lamp_hint:
                        details.append(lamp_hint)
                if not writable:
                    details.append(tr("debug.io_readonly"))
                if cfg is not None:
                    self._debug_output_buttons[name] = control
                previous = control.blockSignals(True)
                control.setChecked(bool(active))
                control.setEnabled(writable and raw is not None)
                control.blockSignals(previous)
            tooltip = "\n".join(details)
            control.setToolTip(tooltip)
            hint.setToolTip(tooltip)
    self.lbl_debug_io_mapping_summary.setText(
        tr("debug.io_counts", di=len(di_map), do=len(do_map)) if mapping is not None
        else tr("debug.mapping_not_loaded"))


def _reset_debug_io_panels(self):
    from devices.io_mapping import IoMapping
    # Showing the saved labels while disconnected must never open the board.
    try:
        mapping = IoMapping.from_json_file(self._default_io_mapping_path())
    except (OSError, ValueError, TypeError, KeyError):
        mapping = None
    _render_channels(self, mapping)
    self.lbl_debug_di_snapshot.setText(tr("debug.di_disconnected"))
    self.lbl_debug_do_snapshot.setText(tr("debug.do_disconnected"))


def _update_debug_io_panels(self, di_word: int, do_word: int) -> None:
    _render_channels(self, self._debug_io_controller.mapping, di_word, do_word)
    self.lbl_debug_di_snapshot.setText(f"DI  0x{di_word:04X}")
    self.lbl_debug_do_snapshot.setText(f"DO  0x{do_word:04X}")


def _open_debug_io(self) -> None:
    runtime_ctrl = self.runtime_controller()
    if runtime_ctrl is None:
        QtWidgets.QMessageBox.warning(self, "DI/DO Debug", "Runtime IO service is unavailable in the current environment")
        return

    if getattr(self, "_runtime_io_ready", False) and getattr(self, "_runtime_io_controller", None) is not None:
        self._apply_runtime_io_debug_state()
        self.lbl_status.setText("Status: DI/DO debug attached to runtime IO")
        return

    if not runtime_ctrl.initialize_startup_io(force=True):
        detail = getattr(self, "_runtime_io_status_detail", "") or "unknown error"
        QtWidgets.QMessageBox.critical(self, "DI/DO Debug", f"Failed to open IO debug: {detail}")
        return

    self._apply_runtime_io_debug_state()
    self.lbl_status.setText("Status: DI/DO debug reloaded from runtime IO")


def _close_debug_io(self, *, silent: bool = False) -> None:
    finish_lamp_test(self)
    if not silent and getattr(self, "_debug_io_uses_runtime_controller", False):
        dialog = self._tool_dialogs.get("io_debug")
        if dialog is not None:
            dialog.close()
            return
    self._debug_io_timer.stop()
    if self._debug_io_controller is not None and not getattr(self, "_debug_io_uses_runtime_controller", False):
        try:
            self._debug_io_controller.clear_outputs()
        except Exception:
            pass
        try:
            self._debug_io_controller.close()
        except Exception:
            pass
    if getattr(self, "_debug_io_uses_runtime_controller", False):
        self._debug_io_uses_runtime_controller = False
    self._debug_io_controller = None
    self.lbl_debug_di_snapshot.setText(tr("debug.di_disconnected"))
    self.lbl_debug_do_snapshot.setText(tr("debug.do_disconnected"))
    _reset_debug_io_panels(self)
    if getattr(self, "_runtime_io_ready", False) and getattr(self, "_runtime_io_controller", None) is not None:
        self._apply_runtime_io_debug_state()
    if not silent:
        self.lbl_status.setText("Status: DI/DO debug closed")


def _refresh_debug_io_snapshot(self) -> None:
    if self._debug_io_controller is None or not self._debug_io_controller.is_open:
        _reset_debug_io_panels(self)
        return
    try:
        di_word = self._debug_io_controller.board.read_di_word()
        do_word = self._debug_io_controller.board.read_do_word()
    except Exception as exc:
        _render_channels(self, self._debug_io_controller.mapping)
        error = tr("debug.io_read_error")
        self.lbl_debug_di_snapshot.setText(f"DI {error} ({exc})")
        self.lbl_debug_do_snapshot.setText(f"DO {error} ({exc})")
        return
    _update_debug_io_panels(self, di_word, do_word)


def _set_debug_output_channel(self, channel: int, on: bool) -> None:
    button = self._debug_do_channel_buttons.get(int(channel))
    if self._debug_io_controller is None or not self._debug_io_controller.is_open:
        QtWidgets.QMessageBox.information(self, "DI/DO Debug", "Open IO debug first")
        if button is not None:
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
        return

    _di_map, do_map = _debug_io_channel_maps(self._debug_io_controller.mapping)
    mapped = do_map.get(int(channel))
    if mapped is None:
        if button is not None:
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
        QtWidgets.QMessageBox.information(self, "DI/DO Debug", f"DO_{channel} is not mapped and cannot be written")
        return

    name, _cfg = mapped
    try:
        if name in _PANEL_LAMPS:
            panel = _lamp_panel(self)
            if panel is not None and button is not None and button.isEnabled() and panel.test_lamp(name, on):
                self._debug_lamp_panel = panel
        else:
            self._debug_io_controller.set_output(name, on)
    except Exception as exc:
        QtWidgets.QMessageBox.critical(self, "DI/DO Debug", f"{name} output failed: {exc}")
    self._refresh_debug_io_snapshot()


def _set_debug_output(self, name: str, on: bool) -> None:
    if self._debug_io_controller is None or not self._debug_io_controller.is_open:
        QtWidgets.QMessageBox.information(self, "DI/DO Debug", "Open IO debug first")
        return
    _di_map, do_map = _debug_io_channel_maps(self._debug_io_controller.mapping)
    for channel, (mapped_name, _cfg) in do_map.items():
        if mapped_name == name:
            self._set_debug_output_channel(channel, on)
            return
    QtWidgets.QMessageBox.information(self, "DI/DO Debug", f"{name} has no mapped output channel")

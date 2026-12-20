from __future__ import annotations

from pathlib import Path

from PySide6 import QtWidgets

from common.app_paths import writable_embedding_test_root
from common.camera_roles import CAMERA_ROLES, normalize_camera_role
from common.safe_io import atomic_write_json, load_json_with_backup
from infrastructure.camera_settings_store import CameraSettingsStore


DEFAULT_ADMIN_PASSWORD = "admin123"
SYSTEM_PASSWORDS_FILENAME = "system_passwords.json"
TOWER_LIGHT_SETTINGS_FILENAME = "tower_light_settings.json"
RUNTIME_RECORD_SETTINGS_FILENAME = "runtime_record_settings.json"
RUNTIME_MODE_SETTINGS_FILENAME = "runtime_mode_settings.json"


def _dialog_style_sheet() -> str:
    return (
        "QDialog{background:#3a3a3a;color:#e0e0e0;}"
        "QLabel{color:#e0e0e0;}"
        "QLineEdit{background:#404040;color:#e0e0e0;border:1px solid #5a5a5a;"
        "padding:5px 6px;border-radius:3px;selection-background-color:#3794ff;}"
        "QSpinBox,QDoubleSpinBox{background:#404040;color:#e0e0e0;border:1px solid #5a5a5a;"
        "padding:4px 6px;border-radius:3px;selection-background-color:#3794ff;}"
        "QPushButton{background:#444444;color:#d0d0d0;border:1px solid #5a5a5a;"
        "padding:5px 18px;border-radius:4px;min-width:72px;}"
        "QPushButton:hover{background:#505050;}"
    )


def _apply_dialog_theme(dialog: QtWidgets.QDialog) -> None:
    dialog.setStyleSheet(_dialog_style_sheet())


class PasswordSettingsStore:
    def __init__(
        self,
        *,
        default_release_password: str,
        default_admin_password: str = DEFAULT_ADMIN_PASSWORD,
    ) -> None:
        self._default_release_password = str(default_release_password).strip() or "1234"
        self._default_admin_password = str(default_admin_password).strip() or DEFAULT_ADMIN_PASSWORD

    def path(self) -> Path:
        config_dir = writable_embedding_test_root(__file__) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        return config_dir / SYSTEM_PASSWORDS_FILENAME

    def default_settings(self) -> dict[str, str]:
        return {
            "run_password": self._default_release_password,
            "engineer_password": self._default_admin_password,
        }

    def load(self) -> dict[str, str]:
        settings = self.default_settings()
        path = self.path()
        raw = load_json_with_backup(path, default={})

        if isinstance(raw, dict):
            run_password = str(raw.get("run_password", "")).strip()
            engineer_password = str(raw.get("engineer_password", "")).strip()
            if run_password:
                settings["run_password"] = run_password
            if engineer_password:
                settings["engineer_password"] = engineer_password

        try:
            self.save(settings)
        except Exception:
            pass
        return settings

    def save(self, settings: dict[str, str]) -> None:
        payload = {
            "run_password": str(settings.get("run_password", self._default_release_password)).strip()
            or self._default_release_password,
            "engineer_password": str(settings.get("engineer_password", self._default_admin_password)).strip()
            or self._default_admin_password,
        }
        atomic_write_json(self.path(), payload, ensure_ascii=False, indent=2)


class TowerLightSettingsStore:
    removed_buzzer_override = False

    def path(self) -> Path:
        config_dir = writable_embedding_test_root(__file__) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        return config_dir / TOWER_LIGHT_SETTINGS_FILENAME

    def default_settings(self) -> dict[str, int]:
        return {
            "ok_flash_ms": 200,
            "ng_flash_ms": 200,
            "ng_buzzer_ms": 500,
            "idle_blue_delay_ms": 30000,
        }

    def load(self) -> dict[str, int]:
        settings = self.default_settings()
        path = self.path()
        raw = load_json_with_backup(path, default={})
        self.removed_buzzer_override = isinstance(raw, dict) and raw.get("prefer_device_buzzer") in (1, "1")

        if isinstance(raw, dict):
            for key in tuple(settings.keys()):
                try:
                    value = int(raw.get(key, settings[key]))
                except Exception:
                    value = settings[key]
                settings[key] = max(0, value)

        try:
            self.save(settings)
        except Exception:
            pass
        return settings

    def save(self, settings: dict[str, int]) -> None:
        defaults = self.default_settings()
        payload = {}
        for key, default_value in defaults.items():
            try:
                payload[key] = max(0, int(settings.get(key, default_value)))
            except Exception:
                payload[key] = default_value
        atomic_write_json(self.path(), payload, ensure_ascii=False, indent=2)


class RuntimeRecordSettingsStore:
    def path(self) -> Path:
        config_dir = writable_embedding_test_root(__file__) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        return config_dir / RUNTIME_RECORD_SETTINGS_FILENAME

    def default_settings(self) -> dict[str, str]:
        return {
            "runtime_records_dir": "",
            "runtime_images_dir": "",
        }

    def load(self) -> dict[str, str]:
        settings = self.default_settings()
        path = self.path()
        raw = load_json_with_backup(path, default={})

        if isinstance(raw, dict):
            settings["runtime_records_dir"] = str(raw.get("runtime_records_dir", "")).strip()
            settings["runtime_images_dir"] = str(raw.get("runtime_images_dir", "")).strip()

        try:
            self.save(settings)
        except Exception:
            pass
        return settings

    def save(self, settings: dict[str, str]) -> None:
        payload = {
            "runtime_records_dir": str(settings.get("runtime_records_dir", "")).strip(),
            "runtime_images_dir": str(settings.get("runtime_images_dir", "")).strip(),
        }
        atomic_write_json(self.path(), payload, ensure_ascii=False, indent=2)


class RuntimeModeSettingsStore:
    def path(self) -> Path:
        config_dir = writable_embedding_test_root(__file__) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        return config_dir / RUNTIME_MODE_SETTINGS_FILENAME

    def default_settings(self) -> dict[str, object]:
        return {
            "auto_show_release_dialog_on_ng": True,
            "camera_layout": "two_top_one_bottom",
            "camera_slots": list(CAMERA_ROLES),
            "cpu_inference_chunk_size": 2,
            "cpu_inference_threads": 0,
        }

    def load(self) -> dict[str, object]:
        settings = self.default_settings()
        path = self.path()
        raw = load_json_with_backup(path, default={})

        if isinstance(raw, dict):
            raw_value = settings["auto_show_release_dialog_on_ng"]
            for key in (
                "auto_show_release_dialog_on_ng",
                "AUTO_SHOW_RELEASE_DIALOG_ON_NG",
                "lock_on_ng",
            ):
                if key in raw:
                    raw_value = raw.get(key)
                    break
            settings["auto_show_release_dialog_on_ng"] = self._as_bool(
                raw_value,
                default=settings["auto_show_release_dialog_on_ng"],
            )
            layout = str(raw.get("camera_layout", settings["camera_layout"]) or "").strip()
            if layout in {
                "row",
                "two_top_one_bottom",
                "one_top_two_bottom",
                "main_left",
                "main_right",
            }:
                settings["camera_layout"] = layout
            settings["camera_slots"] = self._normalize_camera_slots(
                raw.get("camera_slots", settings["camera_slots"])
            )
            settings["cpu_inference_chunk_size"] = self._normalize_cpu_inference_chunk_size(
                raw.get("cpu_inference_chunk_size", settings["cpu_inference_chunk_size"])
            )
            settings["cpu_inference_threads"] = self._normalize_cpu_inference_threads(
                raw.get("cpu_inference_threads", settings["cpu_inference_threads"])
            )

        try:
            self.save(settings)
        except Exception:
            pass
        return settings

    def save(self, settings: dict[str, object]) -> None:
        payload = {
            "auto_show_release_dialog_on_ng": self._as_bool(
                settings.get("auto_show_release_dialog_on_ng", True),
                default=True,
            ),
            "camera_layout": str(settings.get("camera_layout", "two_top_one_bottom") or "two_top_one_bottom").strip(),
            "camera_slots": self._normalize_camera_slots(settings.get("camera_slots", list(CAMERA_ROLES))),
            "cpu_inference_chunk_size": self._normalize_cpu_inference_chunk_size(
                settings.get("cpu_inference_chunk_size", 2)
            ),
            "cpu_inference_threads": self._normalize_cpu_inference_threads(
                settings.get("cpu_inference_threads", 0)
            ),
        }
        if payload["camera_layout"] not in {
            "row",
            "two_top_one_bottom",
            "one_top_two_bottom",
            "main_left",
            "main_right",
        }:
            payload["camera_layout"] = "two_top_one_bottom"
        atomic_write_json(self.path(), payload, ensure_ascii=False, indent=2)

    @staticmethod
    def _as_bool(value: object, *, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
        return bool(default)

    @staticmethod
    def _normalize_camera_slots(value: object) -> list[str]:
        normalized: list[str] = []
        raw_slots = list(value) if isinstance(value, (list, tuple)) else []
        for role in raw_slots:
            role_text = normalize_camera_role(role)
            if role_text and role_text not in normalized:
                normalized.append(role_text)
        for role in CAMERA_ROLES:
            if role not in normalized:
                normalized.append(role)
        return normalized[: len(CAMERA_ROLES)]

    @staticmethod
    def _normalize_cpu_inference_chunk_size(value: object) -> int:
        try:
            chunk_size = int(value)
        except (TypeError, ValueError):
            chunk_size = 2
        return max(1, min(256, chunk_size))

    @staticmethod
    def _normalize_cpu_inference_threads(value: object) -> int:
        try:
            threads = int(value)
        except (TypeError, ValueError):
            threads = 0
        return max(0, min(64, threads))


def prompt_password_dialog(
    parent: QtWidgets.QWidget,
    *,
    title: str,
    label: str,
) -> tuple[str, bool]:
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(320)
    _apply_dialog_theme(dialog)

    layout = QtWidgets.QVBoxLayout(dialog)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)

    prompt_label = QtWidgets.QLabel(label)
    layout.addWidget(prompt_label)

    edit_password = QtWidgets.QLineEdit()
    edit_password.setEchoMode(QtWidgets.QLineEdit.Password)
    layout.addWidget(edit_password)

    button_box = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
    )
    button_box.accepted.connect(dialog.accept)
    button_box.rejected.connect(dialog.reject)
    layout.addWidget(button_box)

    edit_password.returnPressed.connect(dialog.accept)
    edit_password.setFocus()

    if dialog.exec() != QtWidgets.QDialog.Accepted:
        return "", False
    return edit_password.text(), True


def confirm_admin_password(
    parent: QtWidgets.QWidget,
    *,
    admin_password: str,
) -> bool:
    entered_password, ok = prompt_password_dialog(
        parent,
        title="管理员验证",
        label="输入管理员密码：",
    )
    if not ok:
        return False
    if str(entered_password) != str(admin_password):
        QtWidgets.QMessageBox.warning(
            parent,
            "管理员验证",
            "管理员密码错误。",
        )
        return False
    return True


def prompt_change_release_password(parent: QtWidgets.QWidget) -> str | None:
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("修改放行密码")
    dialog.setMinimumWidth(360)
    _apply_dialog_theme(dialog)
    layout = QtWidgets.QFormLayout(dialog)

    label_tip = QtWidgets.QLabel("仅管理员可修改 NG 放行密码。")
    label_tip.setStyleSheet("color:#b8b8b8;")
    layout.addRow(label_tip)

    edit_new_password = QtWidgets.QLineEdit()
    edit_new_password.setEchoMode(QtWidgets.QLineEdit.Password)
    edit_new_password.setPlaceholderText("输入新的放行密码")
    edit_confirm_password = QtWidgets.QLineEdit()
    edit_confirm_password.setEchoMode(QtWidgets.QLineEdit.Password)
    edit_confirm_password.setPlaceholderText("再次输入新密码")
    layout.addRow("新密码", edit_new_password)
    layout.addRow("确认密码", edit_confirm_password)

    button_box = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
    )
    button_box.accepted.connect(dialog.accept)
    button_box.rejected.connect(dialog.reject)
    layout.addRow(button_box)

    while True:
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return None
        new_password = edit_new_password.text().strip()
        confirm_password = edit_confirm_password.text().strip()
        if not new_password:
            QtWidgets.QMessageBox.warning(parent, "修改放行密码", "新密码不能为空。")
            continue
        if new_password != confirm_password:
            QtWidgets.QMessageBox.warning(parent, "修改放行密码", "两次输入的新密码不一致。")
            continue
        return new_password


def prompt_connect_camera_bindings(
    parent: QtWidgets.QWidget,
    *,
    cam1_serial: str,
    cam2_serial: str,
    cam3_serial: str = "",
    cam4_serial: str = "",
    enabled_roles: list[str] | None = None,
    physical_roles_only: bool = False,
    device_configured: bool = False,
) -> tuple[dict[str, str], list[str] | None] | None:
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("连接相机")
    dialog.setMinimumWidth(530)
    dialog.setStyleSheet(_dialog_style_sheet() + """
        QCheckBox {color:#e0e0e0;}
        QCheckBox:disabled {color:#aaa;}
        QLineEdit:read-only {background:#333;color:#bbb;}
        QPushButton#connect {background:#2467ad;color:white;}
        QLabel#hint {color:#b4c3d2;}
    """)
    layout = QtWidgets.QGridLayout(dialog)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(10)
    layout.setColumnStretch(1, 1)
    layout.addWidget(QtWidgets.QLabel("<b>本机相机编号</b>　所有产品共用"), 0, 0, 1, 2)
    edit = QtWidgets.QCheckBox("编辑本机编号")
    edit.setChecked(not device_configured)
    layout.addWidget(edit, 0, 2)
    layout.addWidget(QtWidgets.QLabel("物理相机"), 1, 0)
    layout.addWidget(QtWidgets.QLabel("相机序列号"), 1, 1)
    layout.addWidget(QtWidgets.QLabel("当前产品使用"), 1, 2)
    enabled = set(enabled_roles if enabled_roles is not None else ["cam1"])

    serials_by_role = dict(zip(CAMERA_ROLES, (cam1_serial, cam2_serial, cam3_serial, cam4_serial), strict=True))
    checkboxes = {}
    editors = {}
    for row, role in enumerate(CAMERA_ROLES, start=2):
        checkbox = QtWidgets.QCheckBox("使用", objectName=role + "_used")
        checkbox.setChecked(role in enabled)
        checkbox.setEnabled(not physical_roles_only)
        editor = QtWidgets.QLineEdit(serials_by_role[role], objectName=role)
        editor.setPlaceholderText("未安装可留空")
        editor.setReadOnly(not edit.isChecked())
        edit.toggled.connect(lambda checked, field=editor: field.setReadOnly(not checked))
        layout.addWidget(QtWidgets.QLabel(role.capitalize()), row, 0)
        layout.addWidget(editor, row, 1)
        layout.addWidget(checkbox, row, 2)
        checkboxes[role] = checkbox
        editors[role] = editor

    note = ("当前产品使用的物理相机由「当前产品采集方案」决定。" if physical_roles_only
            else "勾选本产品需要的相机，未勾选的相机仍保留编号。")
    layout.addWidget(QtWidgets.QLabel(note, objectName="hint"), 6, 0, 1, 3)
    warning = QtWidgets.QLabel()
    warning.setWordWrap(True)
    warning.setStyleSheet("color:#ffcc80")
    layout.addWidget(warning, 7, 0, 1, 3)
    buttons = QtWidgets.QHBoxLayout()
    save = QtWidgets.QPushButton("仅保存本机编号")
    buttons.addWidget(save)
    buttons.addStretch()
    cancel = QtWidgets.QPushButton("取消")
    buttons.addWidget(cancel)
    connect = QtWidgets.QPushButton("连接", objectName="connect")
    connect.setDefault(True)
    buttons.addWidget(connect)
    layout.addLayout(buttons, 8, 0, 1, 3)
    result = None

    def validate():
        serials = {role: editor.text().strip() for role, editor in editors.items()}
        try:
            CameraSettingsStore.validate_device_bindings(serials)
        except ValueError as exc:
            warning.setText(str(exc))
            return None
        warning.clear()
        return serials

    def accept(connect_now):
        nonlocal result
        serials = validate()
        if serials is None:
            return
        roles = [role for role, box in checkboxes.items() if box.isChecked()]
        if connect_now:
            if not roles:
                warning.setText("请至少选择一台相机，或先启用产品采集通道。")
                return
            missing = [role for role in roles if not serials[role]]
            if missing:
                warning.setText("请填写物理相机序列号　" + "、".join(missing))
                return
        result = (serials, roles if connect_now else None)
        dialog.accept()

    for editor in editors.values():
        editor.textChanged.connect(validate)
    validate()
    save.clicked.connect(lambda: accept(False))
    connect.clicked.connect(lambda: accept(True))
    cancel.clicked.connect(dialog.reject)
    dialog.exec()
    dialog.deleteLater()
    return result


def prompt_tower_light_settings(
    parent: QtWidgets.QWidget,
    *,
    current_settings: dict[str, int],
) -> dict[str, int] | None:
    from PySide6 import QtCore
    from services.inspection_workflow import active_source, parse
    from ui.workflow_dialog import open_workflow

    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("三色灯序设置")
    dialog.setMinimumWidth(528)
    dialog.setStyleSheet(_dialog_style_sheet() + """
        QLabel#product {font-size:16px; font-weight:600; color:#f1f4f7;}
        QLabel#hint {background:#2c343a; color:#bedff7; padding:10px; border-radius:4px;}
        QSpinBox:read-only {background:#323538; color:#f3f5f7; border-color:#454b50;}
        QPushButton[link="true"] {background:#32455b; border-color:#46668a; color:#cbe6ff; padding:5px 10px;}
        QPushButton[link="true"]:hover {background:#405c7c; border-color:#79b9f2;}
    """)
    grid = QtWidgets.QGridLayout(dialog)
    grid.setContentsMargins(18, 16, 18, 16)
    grid.setHorizontalSpacing(14)
    grid.setVerticalSpacing(10)
    grid.setColumnStretch(1, 1)
    product_dir = getattr(getattr(parent, "session", None), "product_dir", None)
    title = QtWidgets.QLabel(objectName="product")
    title.setTextFormat(QtCore.Qt.PlainText)
    grid.addWidget(title, 0, 0, 1, 4)
    hint = QtWidgets.QLabel(objectName="hint")
    hint.setTextFormat(QtCore.Qt.PlainText)
    hint.setWordWrap(True)
    grid.addWidget(hint, 5, 0, 1, 4)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    grid.addWidget(buttons, 6, 0, 1, 4)

    # Keep the device values separate from the product values shown in read-only rows.
    defaults = TowerLightSettingsStore().default_settings()
    device = {key: int(current_settings.get(key, value)) for key, value in defaults.items()}
    fields = (
        ("ok_flash_ms", "绿灯时长", "green_ms", "绿灯闪烁", "okFlashDuration"),
        ("ng_flash_ms", "红灯时长", "red_ms", "红灯闪烁", "ngFlashDuration"),
        ("ng_buzzer_ms", "NG 蜂鸣时长", "buzzer_ms", "蜂鸣器鸣响", "ngBuzzerDuration"),
        ("idle_blue_delay_ms", "回蓝等待", None, None, "idleBlueDelay"),
    )
    rows = {}

    def edit_yaml(action):
        current = getattr(parent.runtime_ctrl._session, "product_dir", None)
        if not current or Path(product_dir) != Path(current):
            QtWidgets.QMessageBox.information(dialog, "产品已切换", "请重新打开三色灯序设置。")
            dialog.reject()
            return
        open_workflow(parent, focus_action=action)
        refresh()

    for index, (key, label, attr, action, name) in enumerate(fields, 1):
        spin = QtWidgets.QSpinBox()
        spin.setObjectName(name)
        spin.setMinimumWidth(135)
        spin.setRange(10 if key in ("ok_flash_ms", "ng_flash_ms") else 0, 10000 if attr else 600000)
        spin.setSingleStep(10 if attr else 100)
        spin.setSuffix(" ms")
        spin.setValue(device[key])
        source = QtWidgets.QLabel()
        source.setObjectName(name + "Source")
        link = QtWidgets.QPushButton("打开 YAML 流程")
        link.setProperty("link", True)
        link.setObjectName(name + "Yaml")
        link.setAutoDefault(False)
        link.clicked.connect(lambda checked=False, target=action: edit_yaml(target))
        grid.addWidget(QtWidgets.QLabel(label), index, 0)
        grid.addWidget(spin, index, 1)
        grid.addWidget(source, index, 2)
        grid.addWidget(link, index, 3)
        rows[key] = (spin, source, link)

    def refresh():
        flow = None
        error = ""
        try:
            text = active_source(Path(product_dir)) if product_dir else None
            if text is not None:
                flow = parse(text)
        except (OSError, ValueError) as exc:
            error = f"无法确认生效时长，请先检查产品 YAML。{exc}"
        io_only = flow is not None and flow.io_only
        title.setText(f"当前产品   {Path(product_dir).name}" if product_dir else "本机设置")
        fixed_any = False
        axis = getattr(getattr(parent, "runtime_ctrl", None), "io_profile", "") == "axis"
        for key, _, attr, action, _ in fields:
            spin, source, link = rows[key]
            fixed = getattr(flow, attr, None) if attr else None
            if not spin.isReadOnly():
                device[key] = spin.value()
            if not attr and axis:
                value, origin = 0, "双轴立即回蓝"
            elif fixed is not None:
                fixed_any = True
                value, origin = fixed, "产品 YAML"
            else:
                value, origin = device[key], "本机设置"
            readonly = fixed is not None or (not attr and axis) or bool(error)
            spin.setReadOnly(readonly)
            symbols = QtWidgets.QAbstractSpinBox.ButtonSymbols
            spin.setButtonSymbols(symbols.NoButtons if readonly else symbols.UpDownArrows)
            spin.setValue(value)
            source.setText(origin)
            source.setStyleSheet("color:#aaccff" if fixed is not None else "color:#c0cfcd")
            link.setVisible(fixed is not None or (bool(error) and key == "ng_buzzer_ms"))
            link.setToolTip(f"在结果处理中修改「{action}」" if not error else "检查产品 YAML")
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setEnabled(not error)
        if error:
            hint.setText(error)
        elif io_only:
            hint.setText("当前产品只执行 I/O 流程，不判定 OK 或 NG。此处修改的是本机检测设置。")
        elif fixed_any:
            hint.setText("产品 YAML 指定的时长在此只读。点击对应行的「打开 YAML 流程」修改数值，"
                         "校验后启用到当前产品。填「跟随设备」可改用本机设置。")
        else:
            hint.setText("本机设置对未指定时长的检测产品生效。NG 蜂鸣时长设为 0 ms 可关闭蜂鸣。")
        dialog.adjustSize()

    refresh()
    try:
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return None
        return {key: device[key] if spin.isReadOnly() else spin.value()
                for key, (spin, _, _) in rows.items()}
    finally:
        dialog.deleteLater()

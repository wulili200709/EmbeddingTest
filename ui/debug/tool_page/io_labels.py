"""Edit terminal captions in the selected machine's I/O mapping."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtWidgets

from common.safe_io import atomic_write_json
from devices.io_mapping import IoMapping, parse_mapping_json
from ui.i18n import language_code, tr
from .debug_io_flow import _debug_io_channel_maps, _default_channel_title


class IoLabelDialog(QtWidgets.QDialog):
    def __init__(self, parent, path):
        super().__init__(parent)
        self.path = Path(path)
        self.language = language_code()
        self.source = self.path.read_bytes()
        self.data = parse_mapping_json(self.source)
        labels = self.data.get("panel_labels", {})
        if not isinstance(labels, dict) or any(not isinstance(v, dict) for v in labels.values()):
            raise ValueError(tr("debug.io_labels_invalid"))
        self.mapping = IoMapping.from_dict(self.data)
        self.fields = {}
        self.setWindowTitle(f'{tr("debug.edit_io_labels")} · {self.path.name}')
        self.resize(700, min(700, self.screen().availableGeometry().height() - 60))
        self.setStyleSheet("""
            QDialog, QWidget#ports {background:#303030; color:#e3e3e3;}
            QLabel {color:#e3e3e3; background:transparent; border:none;}
            QLineEdit {background:#252525; color:#eee; border:1px solid #565656;
                       padding:4px 7px; border-radius:4px;}
            QLineEdit:focus {border-color:#69a8e6;}
            QPushButton {background:#454545; color:white; padding:6px 15px;
                         border:1px solid #666; border-radius:4px;}
            QPushButton#save {background:#315b94; border-color:#487bb9;}
            QPushButton:hover {border-color:#89b3e3;}
        """)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        hint = QtWidgets.QLabel(tr("debug.io_label_hint"))
        hint.setWordWrap(True)
        layout.addWidget(hint)
        scroll = QtWidgets.QScrollArea()
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        ports = QtWidgets.QWidget()
        ports.setObjectName("ports")
        grid = QtWidgets.QGridLayout(ports)
        grid.setContentsMargins(0, 4, 8, 4)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        inputs, outputs = _debug_io_channel_maps(self.mapping)
        for col, prefix, title, channels in (
            (0, "DI", "debug.io_labels_input", inputs),
            (2, "DO", "debug.io_labels_output", outputs),
        ):
            grid.addWidget(QtWidgets.QLabel(f"{prefix}   {tr(title)}"), 0, col, 1, 2)
            grid.setColumnStretch(col + 1, 1)
            for index in range(16):
                port = f"{prefix}{index}"
                name, _ = channels.get(index, ("", None))
                field = QtWidgets.QLineEdit()
                field.setPlaceholderText(_default_channel_title(name) or tr("debug.unmapped"))
                field.setToolTip(tr("debug.io_assignment", name=name) if name else tr("debug.unmapped"))
                field.setText(labels.get(port, {}).get(self.language, ""))
                self.fields[port] = field
                grid.addWidget(QtWidgets.QLabel(f"{prefix}_{index}"), index + 1, col)
                grid.addWidget(field, index + 1, col + 1)
        scroll.setWidget(ports)
        layout.addWidget(scroll, 1)
        buttons = QtWidgets.QHBoxLayout()
        filename = QtWidgets.QLabel(self.path.name)
        filename.setToolTip(str(self.path))
        buttons.addWidget(filename)
        buttons.addStretch()
        cancel = QtWidgets.QPushButton(tr("debug.io_label_cancel"))
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        save = QtWidgets.QPushButton(tr("debug.io_label_save"))
        save.setObjectName("save")
        save.setDefault(True)
        save.clicked.connect(self.accept)
        buttons.addWidget(save)
        layout.addLayout(buttons)

    def save_labels(self):
        if self.path.read_bytes() != self.source:
            raise ValueError(tr("debug.io_labels_changed"))
        # Patch the original JSON. IoMapping.to_dict() omits board paths and wiring verification.
        labels = dict(self.data.get("panel_labels", {}))
        for port, field in self.fields.items():
            text = field.text().strip()
            row = dict(labels.get(port, {}))
            if text == row.get(self.language, ""):
                continue
            if text:
                row[self.language] = text
            else:
                row.pop(self.language, None)
            if row:
                labels[port] = row
            else:
                labels.pop(port, None)
        if labels != self.data.get("panel_labels", {}):
            atomic_write_json(self.path, {**self.data, "panel_labels": labels})
        self.mapping.panel_labels = labels

    def accept(self):
        try:
            self.save_labels()
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()


def edit_io_labels(owner):
    try:
        dialog = IoLabelDialog(owner.io_debug_page, owner._default_io_mapping_path())
    except (OSError, ValueError, TypeError, KeyError) as exc:
        QtWidgets.QMessageBox.warning(owner.io_debug_page, tr("debug.edit_io_labels"), str(exc))
        return
    try:
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            controller = owner._debug_io_controller
            if controller is not None:
                controller.mapping.panel_labels = dialog.mapping.panel_labels
            owner._refresh_debug_io_snapshot()
    finally:
        dialog.deleteLater()

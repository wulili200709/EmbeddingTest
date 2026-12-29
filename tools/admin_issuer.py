"""Private, offline roster issuer. Launch with py -3.12 -m tools.admin_issuer."""
from __future__ import annotations

import csv
from datetime import datetime
import re
import sys
import zipfile
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets as W

from infrastructure.admin_license import MAX_USERS
from tools import roster_issuer as issuer
from tools.roster_vault import vault_path
from tools.issuer_text import IssuerError, translate

HEADERS = {"工号", "员工工号", "用户名", "user_name", "id", "employee id", "employee_id", "employee number", "staff id"}


def read_entries(path):
    """Accept a single column only. Never evaluate Excel formulas."""
    if path.stat().st_size > 5 * 1024 * 1024:
        raise IssuerError("too_large")
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        with zipfile.ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > 24 * 1024 * 1024:
                raise IssuerError("too_large")
        book = load_workbook(path, read_only=True, data_only=False, keep_links=False)
        try:
            sheet = book.worksheets[0]
            if (sheet.max_row or 0) > 20000 or (sheet.max_column or 0) > 32:
                raise IssuerError("single_column")
            rows = []
            for row in sheet.iter_rows(values_only=True):
                if len(rows) >= 20000:
                    raise IssuerError("too_large")
                rows.append(row)
        finally:
            book.close()
    else:
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeError:
            text = raw.decode("gb18030")
        rows = list(csv.reader(text.splitlines()))
    values = []
    for index, row in enumerate(rows, 1):
        if not row or not any(v is not None and str(v).strip() for v in row):
            continue
        if any(v is not None and str(v).strip() for v in row[1:]):
            raise IssuerError("extra_column", row=index)
        name = str(row[0]).strip()
        if not values and name.lower() in HEADERS:
            continue
        values.append(name)
    return issuer.normalize(values)


def button(parent, title, handler, *, primary=False):
    btn = W.QPushButton(title)
    if primary:
        btn.setObjectName("primary")
    btn.clicked.connect(handler)
    parent.addWidget(btn)
    return btn


def label(text, style=""):
    widget = W.QLabel(text)
    widget.setTextFormat(QtCore.Qt.PlainText)
    widget.setObjectName(style)
    widget.setWordWrap(True)
    return widget


def desktop(name):
    return str(Path(QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DesktopLocation)) / name)


def show_initial_password(owner, name, secret):
    t = owner.text
    dialog = W.QDialog(owner)
    dialog.setWindowTitle(t("initial"))
    dialog.resize(435, 190)
    form = W.QVBoxLayout(dialog)
    form.setSpacing(12)
    form.addWidget(label(f"{name}  ·  {t('initial')}", "section"))
    form.addWidget(label(t("password_hint"), "muted"))
    field = W.QLineEdit()
    field.setReadOnly(True)
    field.setEchoMode(W.QLineEdit.Password)
    field.setContextMenuPolicy(QtCore.Qt.NoContextMenu)
    field.setText(secret)
    form.addWidget(field)
    row = W.QHBoxLayout()
    form.addLayout(row)
    hold = W.QPushButton(t("hold"))
    hold.pressed.connect(lambda: field.setEchoMode(W.QLineEdit.Normal))
    hold.released.connect(lambda: field.setEchoMode(W.QLineEdit.Password))
    row.addWidget(hold)

    def copy():
        clipboard = W.QApplication.clipboard()
        clipboard.setText(secret)
        copy_button.setText(t("copied"))
        def clear():
            if clipboard.text() == secret:
                clipboard.clear()
        timer = QtCore.QTimer(owner)
        timer.setSingleShot(True)
        timer.timeout.connect(clear)
        timer.timeout.connect(timer.deleteLater)
        W.QApplication.instance().aboutToQuit.connect(timer.stop)
        W.QApplication.instance().aboutToQuit.connect(clear)
        def disconnect():
            W.QApplication.instance().aboutToQuit.disconnect(clear)
        timer.timeout.connect(disconnect)
        timer.start(30000)

    copy_button = button(row, t("copy"), copy)
    button(row, t("close"), dialog.accept)
    dialog.exec()
    field.clear()
    dialog.deleteLater()


def preferences():
    return QtCore.QSettings("LCSystem", "AdminIssuer")


def preferred_language(settings):
    default = "en" if QtCore.QLocale.system().language() == QtCore.QLocale.English else "zh"
    return "en" if settings.value("language", default) == "en" else "zh"


class IssuerWindow(W.QWidget):
    def __init__(self, settings=None):
        super().__init__()
        self.settings = settings if settings is not None else preferences()
        self.language = preferred_language(self.settings)
        self.resize(880, 576)
        self.setMinimumSize(782, 506)
        self.setStyleSheet(STYLE)
        self.pending = []
        self.names = []
        self.locked = True
        self.revision = 0
        self.message = None

        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 16)
        outer.setSpacing(16)
        head = W.QHBoxLayout()
        outer.addLayout(head)
        self.title = label("", "title")
        head.addWidget(self.title)
        head.addStretch()
        self.backup_button = button(head, "", self.backup)
        self.restore_button = button(head, "", self.restore)
        self.language_button = button(head, "", self.toggle_language)
        self.language_button.setObjectName("language")
        self.language_button.setMinimumWidth(86)
        body = W.QHBoxLayout()
        body.setSpacing(22)
        outer.addLayout(body, 1)

        left = W.QVBoxLayout()
        left.setSpacing(10)
        body.addLayout(left, 10)
        self.count = label("", "section")
        left.addWidget(self.count)
        self.search = W.QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter)
        left.addWidget(self.search)
        self.table = W.QTableWidget(0, 2)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(31)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.table.itemSelectionChanged.connect(self.selection)
        left.addWidget(self.table, 1)
        options = W.QHBoxLayout()
        left.addLayout(options)
        self.show_button = button(options, "", self.reveal)
        self.remove_button = button(options, "", self.remove)

        right = W.QVBoxLayout()
        right.setSpacing(10)
        body.addLayout(right, 11)
        self.add_title = label("", "section")
        right.addWidget(self.add_title)
        self.input = W.QPlainTextEdit()
        self.input.textChanged.connect(self.update_add)
        right.addWidget(self.input, 1)
        input_row = W.QHBoxLayout()
        right.addLayout(input_row)
        self.import_button = button(input_row, "", self.import_file)
        self.add_button = button(input_row, "", self.add)
        right.addSpacing(6)
        self.deploy = label("", "muted")
        right.addWidget(self.deploy)
        self.filename = label("EmbeddingTest/config/admin_users.lic", "filename")
        self.filename.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        right.addWidget(self.filename)
        self.sign = button(right, "", self.sign_file, primary=True)

        self.status = label("", "status")
        self.status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        outer.addWidget(self.status)
        self.translate_ui()
        self.reload()

    def text(self, key, **values):
        return translate(self.language, key, **values)

    def toggle_language(self):
        self.language = "en" if self.language == "zh" else "zh"
        self.settings.setValue("language", self.language)
        self.translate_ui()

    def translate_ui(self):
        t = self.text
        self.setWindowTitle("LC System · " + t("title"))
        self.language_button.setText("中文" if self.language == "en" else "English")
        for widget, key in (
                (self.title, "title"), (self.backup_button, "backup"), (self.restore_button, "restore"),
                (self.show_button, "initial"), (self.remove_button, "remove"), (self.add_title, "add_title"),
                (self.import_button, "import"), (self.add_button, "add"), (self.sign, "sign"),
                (self.deploy, "deploy")):
            widget.setText(t(key))
        self.search.setPlaceholderText(t("search"))
        self.input.setPlaceholderText(t("hint"))
        self.table.setHorizontalHeaderLabels([t("id"), t("status")])
        self.update_counts()
        for row in range(self.table.rowCount()):
            self.table.item(row, 1).setText(t("pending" if row < len(self.pending) else "issued"))
        if self.message:
            self.notify(self.message[0], **self.message[1])

    def notify(self, key, **values):
        self.message = key, values
        self.status.setText(self.text(key, **values))

    def error(self, exc, fallback):
        if isinstance(exc, IssuerError):
            self.notify(exc.key, **exc.values)
        else:
            self.notify(fallback)

    def reload(self):
        self.locked = True
        self.names = []
        try:
            self.names, self.revision = issuer.roster_summary()
            self.pending = [name for name in self.pending if name not in self.names]
            self.locked = False
            if self.revision:
                try:
                    stamp = datetime.strptime(str(self.revision), "%Y%m%d%H%M%S").strftime("%Y-%m-%d  %H:%M:%S")
                except ValueError:
                    stamp = str(self.revision)
                self.notify("last", time=stamp)
            else:
                self.notify("ready")
        except (OSError, ValueError, KeyError, TypeError):
            self.notify("locked")
        for control in (self.search, self.input, self.import_button, self.backup_button):
            control.setEnabled(not self.locked)
        self.backup_button.setVisible(not self.locked)
        self.restore_button.setVisible(self.locked)
        self.update_add()
        self.refresh()

    def update_add(self):
        self.add_button.setEnabled(not self.locked and bool(self.input.toPlainText().strip()))

    def update_counts(self):
        self.count.setText(self.text("counts", count=len(self.names), pending=len(self.pending)))

    def refresh(self):
        self.update_counts()
        self.sign.setEnabled(not self.locked and bool(self.pending or self.names))
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.pending) + len(self.names))
        for row, name in enumerate(self.pending + self.names):
            self.table.setItem(row, 0, W.QTableWidgetItem(name))
            pending = row < len(self.pending)
            status = W.QTableWidgetItem(self.text("pending" if pending else "issued"))
            status.setForeground(QtGui.QColor("#ffcb77" if pending else "#86dcc8"))
            self.table.setItem(row, 1, status)
        self.filter()
        self.selection()

    def filter(self):
        pattern = self.search.text().strip().upper()
        self.table.clearSelection()
        for row in range(self.table.rowCount()):
            self.table.setRowHidden(row, pattern not in self.table.item(row, 0).text())

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        return self.table.item(rows[0].row(), 0).text() if rows else None

    def selection(self):
        name = self.selected()
        self.show_button.setEnabled(not self.locked and name in self.names)
        self.remove_button.setEnabled(not self.locked and name in self.pending)

    def remove(self):
        name = self.selected()
        if name in self.pending:
            self.pending.remove(name)
            self.refresh()
            self.notify("removed", name=name)

    def append(self, names):
        seen = set(self.names + self.pending)
        fresh = [n for n in names if n not in seen]
        if len(seen) + len(fresh) > MAX_USERS:
            raise IssuerError("limit", count=MAX_USERS)
        if not fresh:
            self.notify("unchanged")
            return
        self.pending.extend(fresh)
        self.search.clear()
        self.refresh()
        self.table.scrollToTop()
        self.notify("added", count=len(fresh), skipped=len(names) - len(fresh))

    def add(self):
        try:
            lines = self.input.toPlainText().strip().splitlines()
            if lines and lines[0].strip().lower() in HEADERS:
                lines.pop(0)
            names = [n for n in re.split(r"[\s,，;；|]+", "\n".join(lines)) if n]
            if names and names[0].lower() in HEADERS:
                names.pop(0)
            self.append(issuer.normalize(names))
            self.input.clear()
        except IssuerError as exc:
            self.error(exc, "empty")

    def import_file(self):
        filename, _ = W.QFileDialog.getOpenFileName(
            self, self.text("import_title"), "", "Excel / CSV (*.xlsx *.csv)")
        if filename:
            try:
                self.append(read_entries(Path(filename)))
            except Exception as exc:
                self.error(exc, "read_failed")

    def reveal(self):
        name = self.selected()
        if self.locked or name not in self.names:
            return
        try:
            secret = issuer.initial_password(name)
        except (OSError, ValueError, KeyError, TypeError):
            self.reload()
            return
        show_initial_password(self, name, secret)

    def sign_file(self):
        if self.locked:
            return
        if self.input.toPlainText().strip():
            self.notify("unfinished")
            return
        filename, _ = W.QFileDialog.getSaveFileName(
            self, self.text("sign"), desktop("admin_users.lic"), self.text("license_filter") + " (*.lic)")
        if not filename:
            return
        dest = Path(filename)
        if dest.name.lower() != "admin_users.lic":
            self.notify("filename")
            return
        self.sign.setEnabled(False)
        self.notify("signing")
        self.status.repaint()
        try:
            roster = issuer.issue(self.names + self.pending, dest)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.error(exc, "sign_failed")
            return
        finally:
            self.sign.setEnabled(not self.locked)
        self.reload()
        self.notify("saved", count=len(roster.users), path=str(dest))

    def passphrase(self, key):
        dialog = W.QInputDialog(self)
        dialog.setWindowTitle(self.text(key))
        dialog.setLabelText(self.text("passphrase"))
        dialog.setTextEchoMode(W.QLineEdit.Password)
        dialog.setOkButtonText(self.text("ok"))
        dialog.setCancelButtonText(self.text("cancel"))
        ok = dialog.exec() == W.QDialog.Accepted
        value = dialog.textValue()
        dialog.setTextValue("")
        dialog.deleteLater()
        return value, ok

    def backup(self):
        path, _ = W.QFileDialog.getSaveFileName(
            self, self.text("backup"), "LC-Admin.lckey", self.text("backup_filter") + " (*.lckey)")
        if not path:
            return
        password, ok = self.passphrase("set_pass")
        if not ok:
            return
        if len(password.strip()) < 12:
            self.notify("short_pass")
            return
        confirm, ok = self.passphrase("repeat_pass")
        if not ok:
            return
        if password != confirm:
            self.notify("mismatch")
            return
        try:
            issuer.backup(Path(path), password)
            self.notify("backed_up")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.error(exc, "backup_failed")

    def restore(self):
        path, _ = W.QFileDialog.getOpenFileName(
            self, self.text("restore"), "", self.text("backup_filter") + " (*.lckey)")
        if not path:
            return
        password, ok = self.passphrase("enter_pass")
        if not ok:
            return
        try:
            issuer.restore(Path(path), password)
            self.reload()
            if not self.locked:
                self.notify("restored")
        except (ValueError, OSError) as exc:
            self.error(exc, "restore_failed")

    def closeEvent(self, event):
        if self.pending or self.input.toPlainText().strip():
            box = W.QMessageBox(W.QMessageBox.Question, self.text("title"), self.text("discard"), parent=self)
            discard = box.addButton(self.text("quit"), W.QMessageBox.DestructiveRole)
            box.setDefaultButton(box.addButton(self.text("cancel"), W.QMessageBox.RejectRole))
            box.exec()
            if box.clickedButton() is not discard:
                event.ignore()
                return
        super().closeEvent(event)


STYLE = """
QWidget {background:#20262e;color:#e7edf4;font:14px "Microsoft YaHei UI"}
QLabel#title {font-size:23px;font-weight:600}
QLabel#section {font-size:16px;font-weight:600}
QLabel#muted {color:#b8c5d3}
QLabel#filename {color:#cde1f7;font-family:"Consolas";font-size:15px}
QLabel#status {color:#b8cde1;border-top:1px solid #3b4653;padding-top:10px}
QLineEdit,QPlainTextEdit,QTableWidget {background:#161c23;border:1px solid #3b4857;border-radius:5px;padding:8px;selection-background-color:#235987;selection-color:#ffffff}
QLineEdit:focus,QPlainTextEdit:focus {border-color:#609bd5}
QTableWidget {alternate-background-color:#1a212a;padding:2px}
QTableWidget::item {padding-left:11px}
QTableWidget::item:selected {background:#235987;color:#fff}
QHeaderView::section {background:#303b49;color:#cbd7e2;border:0;padding:8px 11px}
QPushButton {background:#334050;border:1px solid #48596d;padding:8px 12px;border-radius:5px}
QPushButton:hover {background:#435670}
QPushButton#language {background:#242e39;color:#cde1f7}
QPushButton#language:hover {background:#334050}
QPushButton#primary {background:#236db3;color:white;border:1px solid #448ad3;padding:11px;font-weight:600}
QPushButton#primary:hover {background:#2a80ca}
QPushButton:disabled, QPushButton#primary:disabled {background:#27323d;color:#8795a5}
"""


def main():
    app = W.QApplication(sys.argv)
    app.setStyle("Fusion")
    store = vault_path()
    try:
        store.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        if "--check" not in sys.argv:
            lang = preferred_language(preferences())
            W.QMessageBox.warning(None, translate(lang, "title"), translate(lang, "busy"))
        return 2
    lock = QtCore.QLockFile(str(store) + ".lock")
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        if "--check" not in sys.argv:
            lang = preferred_language(preferences())
            W.QMessageBox.warning(None, translate(lang, "title"), translate(lang, "busy"))
        return 2
    window = IssuerWindow()
    if "--check" in sys.argv:
        for lang in ("zh", "en"):
            window.language = lang
            window.translate_ui()
            if window.title.text() != translate(lang, "title"):
                return 5
        if window.locked:
            return 3
        import tempfile
        from openpyxl import Workbook
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "check.xlsx"
            book = Workbook()
            book.active.append(["Employee ID"])
            book.active.append(["TEST01"])
            book.save(path)
            book.close()
            return 0 if read_entries(path) == ["TEST01"] else 4
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

"""Exercise the operator tool with an isolated test signing identity."""
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Crypto.Cipher import AES
from Crypto.PublicKey import ECC
from openpyxl import Workbook
from PySide6 import QtCore, QtWidgets as W

from infrastructure import admin_license
from infrastructure.audit_store import AuditStore, _hash_password
from tools import admin_issuer, roster_issuer, roster_vault


class EntryTests(unittest.TestCase):
    def test_single_column_excel_and_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.xlsx"
            book = Workbook()
            sheet = book.active
            for cell in ["工号", "", "DEMO01", "demo01", "tEst02", None]:
                sheet.append([cell])
            book.save(path)
            self.assertEqual(admin_issuer.read_entries(path), ["DEMO01", "TEST02"])
            sheet.cell(1, 1).value = "Employee ID"
            book.save(path)
            self.assertEqual(admin_issuer.read_entries(path), ["DEMO01", "TEST02"])
            sheet.append(["=A3"])
            book.save(path)
            book.close()
            with self.assertRaises(ValueError):
                admin_issuer.read_entries(path)
            path = path.with_suffix(".csv")
            path.write_text("工号\nDEMO01\nDEMO01\n\n", encoding="utf-8-sig")
            self.assertEqual(admin_issuer.read_entries(path), ["DEMO01"])
            path.write_text("DEMO01,TEST02", encoding="utf8")
            with self.assertRaises(ValueError):
                admin_issuer.read_entries(path)
        for names in ([""], ["admin"], ["DEMO01", "!!"]):
            with self.assertRaises(ValueError):
                roster_issuer.normalize(names)


@unittest.skipUnless(os.name == "nt", "Windows DPAPI")
class IssuerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "admin_users.lic"
        self.vault = self.root / "test.dpapi"
        key = ECC.generate(curve="Ed25519")
        public = key.public_key().export_key(format="raw").hex()
        self.enterContext(patch.object(roster_issuer, "vault_path", return_value=self.vault))
        for module in (roster_issuer, admin_license):
            self.enterContext(patch.object(module, "PUBLIC_KEY", public))
        self.settings = QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat)
        self.settings.setValue("language", "zh")
        roster_vault.save_vault(self.vault, dict(seed=key.seed.hex(), users={}, revision=0, root="test-root"))

    def test_issue_and_recover_encrypted_backup(self):
        first = roster_issuer.issue(["DEMO01", "DEMO02"], self.path)
        second = roster_issuer.issue(["TEST03"], self.path)
        self.assertGreater(second.revision, first.revision)
        self.assertEqual(second.users[:2], first.users)
        self.assertEqual(second, admin_license.read_roster(self.path))
        state = roster_issuer.load_authority()
        self.assertEqual(set(state), {"seed", "users", "revision"})
        self.assertTrue(roster_vault.load_vault(self.vault)["root"] == "test-root")
        self.assertEqual({"123456"}, {entry[0] for entry in state["users"].values()})
        self.assertEqual(3, len({entry[1] for entry in state["users"].values()}))
        store = AuditStore(self.root / "audit.db")
        store.sync_admin_license(self.path)
        data = self.path.read_text()
        self.assertNotIn(state["seed"], data)
        for name, (secret, _, _) in state["users"].items():
            self.assertNotIn(f'"{secret}"', data)
            self.assertFalse(store.authenticate(name, secret).must_change_password)
        backup, target = self.root / "test.lckey", self.root / "restored.dpapi"
        with self.assertRaises(ValueError):
            roster_issuer.backup(backup, "short")
        password = "temporary test passphrase"
        roster_issuer.backup(backup, password)
        self.assertNotIn(state["seed"], backup.read_text())
        header, encoded = backup.read_text().splitlines()
        self.assertEqual("LC-KEY-2", header)
        data = base64.b64decode(encoded)
        cipher = AES.new(roster_issuer._backup_key(password, data[:16]), AES.MODE_GCM, nonce=data[16:28])
        exported = json.loads(cipher.decrypt_and_verify(data[44:], data[28:44]))
        self.assertEqual(set(exported), {"seed", "users", "revision"})
        self.assertNotIn("test-root", json.dumps(exported))
        with self.assertRaises(ValueError):
            roster_issuer.restore(backup, password + "!", vault=target)
        self.assertFalse(target.exists())
        roster_issuer.restore(backup, password, vault=target)
        self.assertTrue(roster_issuer.load_authority(target) == state)
        self.assertNotIn("root", roster_vault.load_vault(target))
        with self.assertRaises(ValueError):
            roster_issuer.restore(backup, password, vault=target)

    def test_old_backup_restores_roster_only(self):
        legacy = self.root / "legacy.lckey"
        target = self.root / "migrated.dpapi"
        password = "test old passphrase"
        roster_issuer.issue(["DEMO01"], self.path)
        salt, nonce = os.urandom(16), os.urandom(12)
        cipher = AES.new(roster_issuer._backup_key(password, salt), AES.MODE_GCM, nonce=nonce)
        raw = json.dumps(roster_vault.load_vault(self.vault)).encode()
        data, tag = cipher.encrypt_and_digest(raw)
        legacy.write_text("LC-KEY-1\n" + base64.b64encode(salt + nonce + tag + data).decode())
        roster_issuer.restore(legacy, password, vault=target)
        self.assertNotIn("root", roster_vault.load_vault(target))
        roster_issuer.issue(["TEST02"], self.path, vault=target)
        self.assertEqual([u[0] for u in admin_license.read_roster(self.path).users], ["DEMO01", "TEST02"])

    def test_reject_non_employee_account_in_vault(self):
        with self.assertRaises(ValueError):
            roster_issuer.initial_password("admin")
        data = roster_vault.load_vault(self.vault)
        data["users"]["admin"] = ["test-root", "salt", "hash"]
        roster_vault.save_vault(self.vault, data)
        with self.assertRaises(ValueError):
            roster_issuer.roster_summary()
        with self.assertRaises(ValueError):
            roster_issuer.issue(["DEMO01"], self.path)
        self.assertFalse(self.path.exists())

    def test_upgrade_pending_accounts_and_preserve_manual_changes(self):
        state = roster_issuer.load_authority()
        names = ["DEMO01", "DEMO02", "DEMO03", "DEMO04"]
        state["users"] = {n: ["old", *_hash_password("old")] for n in names}
        roster_vault.save_vault(self.vault, state)
        store = AuditStore(self.root / "old.db")
        with store.connect() as db:
            db.execute("INSERT INTO admin_roster_state VALUES(1,1,'previous')")
            for n, (_, salt, digest) in state["users"].items():
                db.execute("""INSERT INTO users(user_name,password_salt,password_hash,role_key,
                                             enabled,is_super_admin,must_change_password,created_at)
                              VALUES(?,?,?,'admin',?,0,1,'before')""", (n, salt, digest, n != "DEMO04"))
        db.close()
        store.set_user_password_by_name("DEMO02", "personal")
        store.set_user_password_by_name("DEMO03", "manual-reset", must_change_password=True)
        roster_issuer.issue(["DEMO05"], self.path)
        self.assertIn("更新初始密码策略 1 人", store.sync_admin_license(self.path))
        self.assertFalse(store.authenticate("DEMO01", "123456").must_change_password)
        self.assertFalse(store.authenticate("DEMO05", "123456").must_change_password)
        self.assertIsNone(store.authenticate("DEMO01", "old"))
        self.assertIsNone(store.authenticate("DEMO02", "123456"))
        self.assertFalse(store.authenticate("DEMO02", "personal").must_change_password)
        self.assertTrue(store.authenticate("DEMO03", "manual-reset").must_change_password)
        self.assertIsNone(store.authenticate("DEMO04", "123456"))
        self.assertNotIn("更新初始密码策略", store.sync_admin_license(self.path))

    def test_gui_paste_select_sign_and_missing_key(self):
        app = W.QApplication.instance() or W.QApplication([])
        window = admin_issuer.IssuerWindow(self.settings)
        self.assertFalse(window.locked)
        self.assertFalse(hasattr(window, "root_button"))
        self.assertFalse(window.add_button.isEnabled())
        window.input.setPlainText("工号\nDEMO01\n\ndemo02\nDEMO01")
        window.add_button.click()
        self.assertEqual(["DEMO01", "DEMO02"], window.pending)
        window.table.selectRow(1)
        window.remove_button.click()
        self.assertEqual(["DEMO01"], window.pending)
        with patch.object(W.QFileDialog, "getSaveFileName", return_value=(str(self.path), "")):
            window.sign.click()
        self.assertEqual(["DEMO01"], window.names)
        self.assertEqual([], window.pending)
        self.assertEqual(admin_license.read_roster(self.path).users[0][0], "DEMO01")
        with patch.object(admin_issuer, "show_initial_password") as show:
            window.table.selectRow(0)
            window.show_button.click()
            self.assertEqual(show.call_args.args[1], "DEMO01")
            window.table.clearSelection()
            window.reveal()
            show.assert_called_once()
        with patch.object(roster_issuer, "vault_path", return_value=self.root / "missing.dpapi"):
            window.reload()
            self.assertTrue(window.locked)
            self.assertFalse(window.sign.isEnabled())
            self.assertFalse(window.show_button.isEnabled())
            window.language_button.click()
            self.assertIn("Windows account", window.status.text())
            self.assertEqual(window.restore_button.text(), "Restore key")
        window.close()
        window.deleteLater()
        app.processEvents()

    def test_live_language_switch_preserves_work_and_translates_errors(self):
        app = W.QApplication.instance() or W.QApplication([])
        roster_issuer.issue(["DEMO01"], self.path)
        window = admin_issuer.IssuerWindow(self.settings)
        window.input.setPlainText("Employee ID\nTEST02")
        window.add_button.click()
        window.search.setText("test")
        window.table.selectRow(0)
        window.input.setPlainText("AB")
        window.add_button.click()
        self.assertIn("请检查", window.status.text())
        window.language_button.click()
        self.assertIn("6 letters or digits", window.status.text())
        self.assertEqual(window.search.text(), "test")
        self.assertEqual(window.selected(), "TEST02")
        self.assertEqual(window.input.toPlainText(), "AB")
        self.assertEqual(window.pending, ["TEST02"])
        self.assertEqual(window.table.item(0, 1).text(), "Pending")
        self.assertEqual(window.table.item(1, 1).text(), "Issued")
        self.assertEqual(window.table.horizontalHeaderItem(0).text(), "Employee ID")
        self.assertEqual(window.sign.text(), "Create license")
        self.assertEqual(window.language_button.text(), "中文")
        for widget in window.findChildren(W.QLabel) + window.findChildren(W.QPushButton):
            if widget is not window.language_button:
                self.assertNotRegex(widget.text(), r"[\u4e00-\u9fff]")
        window.input.clear()
        window.remove_button.click()
        window.close()
        window.deleteLater()
        reopened = admin_issuer.IssuerWindow(self.settings)
        self.assertEqual(reopened.language, "en")
        reopened.language_button.click()
        self.assertEqual(reopened.title.text(), "管理员授权")
        reopened.close()
        reopened.deleteLater()
        app.processEvents()

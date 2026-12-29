"""Offline administrator import and login, no production DB or signing key."""
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from Crypto.PublicKey import ECC
from Crypto.Signature import eddsa

from infrastructure import admin_license
from infrastructure.audit_store import AuditStore, PermissionService, _hash_password


class LicenseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = AuditStore(self.root / "audit.db")
        self.path = self.root / "config/admin_users.lic"
        self.path.parent.mkdir()
        self.key = ECC.generate(curve="Ed25519")
        self.enterContext(patch.object(admin_license, "PUBLIC_KEY",
                                      self.key.public_key().export_key(format="raw").hex()))
        self.enterContext(patch("infrastructure.audit_store.writable_embedding_test_root",
                                return_value=self.root))
        self.accounts = [["DEMO01", *_hash_password("temp1234")],
                         ["DEMO02", *_hash_password("temp5678")]]

    def sign(self, revision=1, rows=None, key=None):
        payload = dict(purpose=admin_license.PURPOSE, revision=revision,
                       users=self.accounts if rows is None else rows)
        signer = eddsa.new(key or self.key, "rfc8032")
        signature = signer.sign(admin_license.encode_payload(payload)).hex()
        self.path.write_text(json.dumps(dict(payload=payload, signature=signature)), encoding="utf8")

    def count_events(self):
        with closing(self.store.connect()) as db:
            return db.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0]

    def test_no_promotion_or_reactivation_including_case_variations(self):
        self.store.create_user("demo01", "kept", "operator")
        self.store.create_user("DEMO02", "disabled", "admin", enabled=False)
        before = self.store.users()
        self.sign()
        self.assertIn("新增 0 人", self.store.load_startup_roster())
        self.assertEqual(before, AuditStore(self.root / "audit.db").users())
        self.assertEqual(self.store.authenticate("demo01", "kept").role_key, "operator")
        self.assertIsNone(self.store.authenticate("DEMO02", "disabled"))
        self.assertIsNone(self.store.authenticate("DEMO01", "temp1234"))

    def test_idempotent_seed_and_no_rollback_or_password_reset(self):
        self.sign()
        self.store.sync_admin_license(self.path, seed=True)
        self.assertIn("已验证", self.store.load_startup_roster())
        self.assertEqual(0, self.count_events())
        self.assertEqual(3, len(self.store.users()))
        self.store.set_user_password_by_name("DEMO01", "changed")
        first = self.path.read_bytes()
        self.sign(2, [["DEMO01", *_hash_password("another")], ["DEMO03", *_hash_password("third")]])
        self.assertIn("新增 1 人", self.store.load_startup_roster())
        self.assertEqual(4, len(self.store.users()))
        self.assertFalse(self.store.authenticate("DEMO01", "changed").must_change_password)
        self.assertIn("已验证", self.store.load_startup_roster())
        with self.assertLogs("lc_system.roster", level="WARNING"):
            self.path.write_bytes(first)
            self.assertIn("过旧", self.store.load_startup_roster())
            self.sign(2)
            self.assertIn("冲突", self.store.load_startup_roster())
        self.assertEqual(1, self.count_events())
        self.assertEqual(4, len(self.store.users()))

    def test_invalid_input_and_foreign_key_cannot_add_accounts(self):
        with self.assertLogs("lc_system.roster", level="WARNING"):
            self.assertIn("未找到", self.store.load_startup_roster())
            self.sign()
            self.path.write_bytes(self.path.read_bytes().replace(b"DEMO01", b"DEMO99"))
            self.assertIn("无效", self.store.load_startup_roster())
            self.sign(key=ECC.generate(curve="Ed25519"))
            self.assertIn("无效", self.store.load_startup_roster())
            for rows in ([], self.accounts * 2, [self.accounts[0] + ["super_admin"]],
                         [["admin", *self.accounts[0][1:]]]):
                self.sign(rows=rows)
                self.assertIn("未更新", self.store.load_startup_roster())
        self.assertEqual(1, len(self.store.users()))
        self.assertEqual(0, self.count_events())
        for data in (b'{"payload":1,"payload":1}', b"[" * 5000, b"\xff",
                     b"x" * (admin_license.MAX_BYTES + 1)):
            with self.assertRaises(ValueError):
                admin_license.verify_roster(data)

    def test_import_rolls_back_on_database_failure(self):
        self.sign()
        with closing(self.store.connect()) as db, db:
            db.execute("""CREATE TRIGGER reject_insert BEFORE INSERT ON users
                          WHEN new.user_name='DEMO02' BEGIN SELECT RAISE(ABORT,'test'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.sync_admin_license(self.path)
        self.assertEqual(1, len(self.store.users()))
        with closing(self.store.connect()) as db:
            self.assertIsNone(db.execute("SELECT * FROM admin_roster_state").fetchone())
        self.assertEqual(0, self.count_events())

    def test_signed_accounts_login_directly_without_change_dialog(self):
        from ui.shell import main_window as shell
        self.sign(rows=[["DEMO01", *_hash_password("123456")]])
        self.store.load_startup_roster()
        service = PermissionService(self.store)
        dialog = Mock()
        ctx = SimpleNamespace(_audit_store=self.store, _permission_service=service,
                              _audit_event=Mock(), _sync_permission_ui=Mock(), _bottom_status_bar=Mock(),
                              _show_change_current_user_password=dialog)
        with patch.object(shell, "LoginDialog") as login:
            login.return_value.exec.return_value = shell.QtWidgets.QDialog.DialogCode.Accepted
            login.return_value.credentials.return_value = ("DEMO01", "123456")
            shell.MainWindow._show_login_dialog(ctx)
        dialog.assert_not_called()
        self.assertEqual(service.user_name, "DEMO01")
        self.assertTrue(service.has("product.create"))
        self.assertFalse(service.has("user.manage"))
        self.assertFalse(any(row["must_change_password"] for row in self.store.users()))

    def test_explicit_password_reset_still_enforced(self):
        from ui.shell import main_window as shell
        self.sign()
        self.store.load_startup_roster()
        self.store.set_user_password_by_name("DEMO01", "temp1234", must_change_password=True)
        service = PermissionService(self.store)
        user = service.login("DEMO01", "temp1234")
        self.assertTrue(user.must_change_password)
        self.assertFalse(user.is_super_admin)
        self.assertFalse(service.has("product.create"))
        ctx = SimpleNamespace(_audit_store=self.store, _permission_service=service,
                              _audit_event=Mock(), _sync_permission_ui=Mock(), _bottom_status_bar=Mock())
        ctx._show_change_current_user_password = lambda **kw: shell.MainWindow._show_change_current_user_password(ctx, **kw)
        accepted = shell.QtWidgets.QDialog.DialogCode.Accepted
        with patch.object(shell, "LoginDialog") as login, patch.object(shell, "ChangePasswordDialog") as change, \
                patch.object(shell.QtWidgets, "QMessageBox") as message:
            login.return_value.exec.return_value = accepted
            login.return_value.credentials.return_value = ("DEMO01", "temp1234")
            change.return_value.exec.side_effect = [0, accepted, accepted]
            change.return_value.password.side_effect = ["temp1234", "personal", "personal"]
            shell.MainWindow._show_login_dialog(ctx)
            self.assertEqual(service.user_name, "operator")
            self.assertTrue(self.store.authenticate("DEMO01", "temp1234").must_change_password)
            shell.MainWindow._show_login_dialog(ctx)
            message.warning.assert_called_once()
        self.assertEqual(service.user_name, "DEMO01")
        self.assertTrue(service.has("product.create"))
        self.assertIsNone(self.store.authenticate("DEMO01", "temp1234"))
        self.assertFalse(self.store.authenticate("DEMO01", "personal").must_change_password)
        self.store.set_role_permissions("admin", {"user.manage"})
        self.assertFalse(service.has("user.manage"))
        self.store.set_user_password_by_name("admin", "test-root")
        service.login("admin", "test-root")
        self.assertTrue(service.has("user.manage"))

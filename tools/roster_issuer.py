"""Operator-only license creation. This module is outside the application's packages."""
from __future__ import annotations

import base64
import json
import secrets
from datetime import datetime
from pathlib import Path

from Crypto.Cipher import AES
from Crypto.Protocol.KDF import scrypt
from Crypto.Signature import eddsa

from common.admin_trust import PUBLIC_KEY
from common.safe_io import atomic_write_text
from infrastructure.admin_license import MAX_USERS, PURPOSE, USER_ID, encode_payload, verify_roster
from infrastructure.audit_store import _hash_password
from tools.issuer_text import IssuerError
from tools.roster_vault import load_vault, save_vault, vault_path


INITIAL_PASSWORD = "123456"


def normalize(values):
    result = []
    seen = set()
    for value in values:
        name = "" if value is None else str(value).strip().upper()
        if not name:
            continue
        if not USER_ID.fullmatch(name):
            raise IssuerError("bad_id", name=name[:32])
        if name not in seen:
            seen.add(name)
            result.append(name)
    if not result:
        raise IssuerError("empty")
    if len(result) > MAX_USERS:
        raise IssuerError("limit", count=MAX_USERS)
    return result


def _key(state):
    key = eddsa.import_private_key(bytes.fromhex(state["seed"]))
    if key.public_key().export_key(format="raw").hex() != PUBLIC_KEY:
        raise IssuerError("key_error")
    return key


def _signing_fields(state):
    # Only the signing identity and ordinary employee accounts are portable.
    # In particular, do not carry unrelated credentials from legacy vaults.
    users = state["users"]
    if (not isinstance(users, dict) or len(users) > MAX_USERS
            or any(not USER_ID.fullmatch(name) or not isinstance(entry, list)
                   or len(entry) != 3 or not all(isinstance(v, str) for v in entry)
                   for name, entry in users.items())
            or type(state["revision"]) is not int or not 0 <= state["revision"] < 2**63):
        raise IssuerError("key_error")
    return {field: state[field] for field in ("seed", "revision", "users")}


def _read_local(path):
    state = load_vault(path or vault_path())
    _key(state)
    return state


def load_authority(path=None):
    return _signing_fields(_read_local(path))


def roster_summary():
    state = load_authority()
    return list(state["users"]), state["revision"]


def initial_password(name):
    if not isinstance(name, str) or not USER_ID.fullmatch(name):
        raise IssuerError("key_error")
    return load_authority()["users"][name][0]


def issue(values, destination: Path, *, vault=None):
    path = vault or vault_path()
    # Preserve unrelated local data when updating an existing workstation.
    state = _read_local(path)
    users = _signing_fields(state)["users"]
    names = normalize(values)
    if len(set(users).union(names)) > MAX_USERS:
        raise IssuerError("limit", count=MAX_USERS)
    if destination.suffix.lower() != ".lic":
        raise IssuerError("filename")
    # A restored pre-update vault may still contain per-user temporary passwords.
    # Preserve the original random salt to identify untouched factory credentials.
    for name in dict.fromkeys([*users, *names]):
        previous = users.get(name)
        if previous and previous[0] == INITIAL_PASSWORD:
            continue
        salt, digest = _hash_password(INITIAL_PASSWORD, previous[1] if previous else None)
        users[name] = [INITIAL_PASSWORD, salt, digest]
    revision = max(int(datetime.now().strftime("%Y%m%d%H%M%S")), state["revision"] + 1)
    payload = {"purpose": PURPOSE, "revision": revision,
               "users": [[name, salt, digest] for name, (_, salt, digest) in users.items()]}
    signature = eddsa.new(_key(state), "rfc8032").sign(encode_payload(payload))
    text = json.dumps({"payload": payload, "signature": signature.hex()}, separators=(",", ":"))
    verified = verify_roster(text.encode("utf-8"))
    # Keep credentials recoverable even if writing a removable destination fails.
    state["revision"] = revision
    save_vault(path, state)
    atomic_write_text(destination, text)
    return verified


def _backup_key(password, salt):
    if len(password.strip()) < 12:
        raise IssuerError("short_pass")
    return scrypt(password.encode("utf-8"), salt, 32, N=2**16, r=8, p=1)


def backup(path: Path, password: str, *, vault=None):
    if path.suffix.lower() != ".lckey":
        raise IssuerError("backup_type")
    state = load_authority(vault)
    salt, nonce = secrets.token_bytes(16), secrets.token_bytes(12)
    cipher = AES.new(_backup_key(password, salt), AES.MODE_GCM, nonce=nonce)
    data, tag = cipher.encrypt_and_digest(json.dumps(state).encode("utf-8"))
    atomic_write_text(path, "LC-KEY-2\n" + base64.b64encode(salt + nonce + tag + data).decode("ascii"))


def restore(path: Path, password: str, *, vault=None):
    target = vault or vault_path()
    if target.exists():
        raise IssuerError("exists")
    if path.stat().st_size > 4 * 1024 * 1024:
        raise IssuerError("too_large")
    try:
        header, encoded = path.read_text(encoding="ascii").splitlines()
        data = base64.b64decode(encoded, validate=True)
        if header not in {"LC-KEY-1", "LC-KEY-2"} or len(data) < 45:
            raise ValueError
        cipher = AES.new(_backup_key(password, data[:16]), AES.MODE_GCM, nonce=data[16:28])
        state = json.loads(cipher.decrypt_and_verify(data[44:], data[28:44]))
        _key(state)
        state = _signing_fields(state)
    except (TypeError, ValueError, KeyError, RecursionError) as exc:
        raise IssuerError("restore_failed") from exc
    save_vault(target, state)

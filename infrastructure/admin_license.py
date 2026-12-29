"""Verify offline administrator grants. Only the embedded public key is trusted."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from Crypto.Signature import eddsa

from common.admin_trust import PUBLIC_KEY

PURPOSE = "LC-System/admin-users/v1"
MAX_USERS = 5000
MAX_BYTES = 2 * 1024 * 1024
USER_ID = re.compile(r"[A-Z0-9]{6}")


def encode_payload(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("授权名单存在重复字段")
        obj[key] = value
    return obj


@dataclass(frozen=True)
class AdminRoster:
    revision: int
    signature: str
    # Only salted initial password verifiers travel with the signed list.
    users: tuple[tuple[str, str, str], ...]


def verify_roster(data: bytes) -> AdminRoster:
    if len(data) > MAX_BYTES:
        raise ValueError("授权名单超过大小限制")
    try:
        doc = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_no_duplicates)
        if not isinstance(doc, dict) or set(doc) != {"payload", "signature"}:
            raise ValueError
        payload, signature = doc["payload"], doc["signature"]
        if not isinstance(signature, str) or not re.fullmatch("[a-f0-9]{128}", signature):
            raise ValueError
        key = eddsa.import_public_key(bytes.fromhex(PUBLIC_KEY))
        eddsa.new(key, "rfc8032").verify(encode_payload(payload), bytes.fromhex(signature))
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("授权文件格式或签名无效，请使用负责人签发的原始文件") from exc
    if (not isinstance(payload, dict) or set(payload) != {"purpose", "revision", "users"}
            or payload["purpose"] != PURPOSE or type(payload["revision"]) is not int
            or not 0 < payload["revision"] < 2**63 or not isinstance(payload["users"], list)
            or not 1 <= len(payload["users"]) <= MAX_USERS):
        raise ValueError("授权名单类型、版本或人数无效")
    rows = []
    seen = set()
    for entry in payload["users"]:
        if (not isinstance(entry, list) or len(entry) != 3
                or not all(isinstance(item, str) for item in entry)):
            raise ValueError("授权名单人员格式无效")
        name, salt, digest = entry
        if (not USER_ID.fullmatch(name) or name in seen or not re.fullmatch("[a-f0-9]{32}", salt)
                or not re.fullmatch("[a-f0-9]{64}", digest)):
            raise ValueError("工号重复或账号数据无效")
        seen.add(name)
        rows.append((name, salt, digest))
    return AdminRoster(payload["revision"], signature, tuple(rows))


def read_roster(path: Path) -> AdminRoster:
    with path.open("rb") as stream:
        return verify_roster(stream.read(MAX_BYTES + 1))

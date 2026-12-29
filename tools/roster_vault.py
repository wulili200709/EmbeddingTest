"""Private state for the separate signing workstation. Never bundled in LC System."""
from __future__ import annotations

import base64
import ctypes
import json
import os
from pathlib import Path

from common.safe_io import atomic_write_text


def vault_path():
    return Path(os.environ["LOCALAPPDATA"]) / "LCSystem" / "Authority" / "admin-issuer.dpapi"


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("ptr", ctypes.c_void_p)]


def _dpapi(data: bytes, *, protect: bool) -> bytes:
    # No machine-wide scope and no interactive prompts. Windows protects the
    # blob for the user running this tool, independently of the distribution.
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    func = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    func.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                     ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_Blob)]
    func.restype = ctypes.c_int
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    buffer = ctypes.create_string_buffer(data)
    source = _Blob(len(data), ctypes.addressof(buffer))
    out = _Blob()
    try:
        if not func(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(out)):
            raise ctypes.WinError(ctypes.get_last_error())
        return ctypes.string_at(out.ptr, out.size)
    finally:
        if out.ptr:
            ctypes.memset(out.ptr, 0, out.size)
            kernel.LocalFree(out.ptr)
        ctypes.memset(source.ptr, 0, source.size)


def load_vault(path: Path) -> dict:
    data = base64.b64decode(path.read_bytes(), validate=True)
    return json.loads(_dpapi(data, protect=False))


def save_vault(path: Path, state: dict):
    protected = _dpapi(json.dumps(state).encode("utf-8"), protect=True)
    atomic_write_text(path, base64.b64encode(protected).decode("ascii"))

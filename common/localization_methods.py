"""Persisted localization methods used by the editor and inspection runtime."""

SHAPE_METHODS = ("shape", "shape_gradient")
SUPPORTED_LOC_METHODS = (*SHAPE_METHODS, "ncc")


def normalize_loc_method(method: object, *, default: str = "shape") -> str:
    value = str(method or "").strip().lower()
    if value == "line2dup":
        return "shape"
    if value in SUPPORTED_LOC_METHODS:
        return value
    return default if default in SUPPORTED_LOC_METHODS else "shape"

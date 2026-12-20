"""Persisted localization methods used by the editor and inspection runtime."""

SHAPE_METHODS = ("shape", "shape_gradient")
SUPPORTED_LOC_METHODS = (*SHAPE_METHODS, "ncc")


class TemplateMatchMiss(RuntimeError):
    """The locator ran successfully but found no acceptable template in this image."""


def is_template_match_miss(error: RuntimeError) -> bool:
    # Older locators use plain RuntimeError. Only accept their exact no-hit messages.
    return isinstance(error, TemplateMatchMiss) or (
        type(error) is RuntimeError and error.args in (
            ("match failure",), ("NCC did not find any match.",)
        )
    )


def normalize_loc_method(method: object, *, default: str = "shape") -> str:
    value = str(method or "").strip().lower()
    if value == "line2dup":
        return "shape"
    if value in SUPPORTED_LOC_METHODS:
        return value
    return default if default in SUPPORTED_LOC_METHODS else "shape"

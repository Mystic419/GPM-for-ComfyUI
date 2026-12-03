"""Validation and compilation of MOSS-Image pixel-layout drafts."""
from __future__ import annotations

import json
import math
from typing import Any


def _fields(value: Any, allowed: set[str], required: set[str], location: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object")
    missing, extra = required - value.keys(), value.keys() - allowed
    if missing or extra:
        raise ValueError(f"{location}: missing fields {sorted(missing)}, unsupported fields {sorted(extra)}")


def _text(value: Any, location: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be nonempty text")


def _strings(value: Any, location: str) -> None:
    if not isinstance(value, list):
        raise ValueError(f"{location} must be an array of strings")
    for index, item in enumerate(value):
        _text(item, f"{location}[{index}]")


def compile_layout(draft: dict[str, Any]) -> dict[str, Any]:
    """Return model-facing centered yxyx boxes, retaining the item order."""
    keys = {"width", "height", "bbox_coord_space", "bbox_format", "summary", "items"}
    _fields(draft, keys, keys, "layout")
    width, height = draft["width"], draft["height"]
    for name, dimension in (("width", width), ("height", height)):
        if type(dimension) is not int or dimension <= 0 or dimension % 16:
            raise ValueError(f"{name} must be a positive integer divisible by 16")
    if draft["bbox_coord_space"] != "abs" or draft["bbox_format"] != "xyxy":
        raise ValueError("editable layouts require abs coordinates and xyxy boxes")
    summary = draft["summary"]
    _fields(summary, {"caption", "meta", "canvas", "palette"}, {"caption"}, "summary")
    _text(summary["caption"], "summary.caption")
    if "canvas" in summary and summary["canvas"] not in ("single", "multi_panel", "collage"):
        raise ValueError("summary.canvas must be single, multi_panel, or collage")
    for key in ("meta", "palette"):
        if key in summary:
            _strings(summary[key], f"summary.{key}")
    items = draft["items"]
    if not isinstance(items, list) or not items:
        raise ValueError("items must be a nonempty array")
    compiled = []
    for index, item in enumerate(items):
        label = f"items[{index}]"
        _fields(item, {"label", "caption", "bbox", "text", "tags", "palette"},
                {"label", "caption", "bbox"}, label)
        if item["label"] not in ("object", "character", "text"):
            raise ValueError(f"{label}.label must be object, character, or text")
        _text(item["caption"], f"{label}.caption")
        if item["label"] == "text" and "text" not in item:
            raise ValueError(f"{label} requires exact visible text")
        if "text" in item:
            _text(item["text"], f"{label}.text")
        for key in ("tags", "palette"):
            if key in item:
                _strings(item[key], f"{label}.{key}")
        box = item["bbox"]
        if not isinstance(box, list) or len(box) != 4 or any(
            isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) for n in box
        ):
            raise ValueError(f"{label}.bbox must contain four finite numbers")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"{label}.bbox must be ordered and inside the canvas")
        converted = dict(item)
        converted["bbox"] = [math.floor(y0) - height // 2, math.floor(x0) - width // 2,
                             math.ceil(y1) - height // 2, math.ceil(x1) - width // 2]
        compiled.append(converted)
    return {"summary": dict(summary), "items": compiled,
            "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def compile_layout_json(text: str) -> str:
    try:
        draft = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid MOSS layout JSON: {exc}") from exc
    return json.dumps(compile_layout(draft), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def grounded_response_to_draft(response: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    """Convert Qwen3's 0..1000 xyxy grounding into an editable pixel draft."""
    if not isinstance(response, dict):
        raise ValueError("grounding response must be an object")
    summary, items = response.get("summary"), response.get("items")
    _text(summary, "grounding summary")
    if not isinstance(items, list) or not items:
        raise ValueError("grounding items must be a nonempty array")
    converted = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"grounding items[{index}] must be an object")
        box = item.get("bbox_2d")
        if not isinstance(box, list) or len(box) != 4 or any(
            isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) for n in box
        ):
            raise ValueError(f"grounding items[{index}].bbox_2d must contain four finite numbers")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
            raise ValueError(f"grounding items[{index}].bbox_2d must be ordered within 0..1000")
        entry = {"label": item.get("label"), "caption": item.get("caption"),
                 "bbox": [x0 * width / 1000, y0 * height / 1000,
                          x1 * width / 1000, y1 * height / 1000]}
        if "text" in item:
            entry["text"] = item["text"]
        converted.append(entry)
    draft = {"width": width, "height": height, "bbox_coord_space": "abs", "bbox_format": "xyxy",
             "summary": {"caption": summary}, "items": converted}
    compile_layout(draft)  # Validate before any caller can persist the draft.
    return draft


class GPMMOSSLayoutCompiler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"layout_json": ("STRING", {"multiline": True, "default": ""})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("moss_prompt",)
    FUNCTION = "run"
    CATEGORY = "GPM/MOSS"

    def run(self, layout_json: str):
        return (compile_layout_json(layout_json),)

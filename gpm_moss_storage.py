"""Non-destructive storage of editable MOSS layouts in image sidecars."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .gpm_moss_layout import compile_layout

MOSS_LAYOUT_KEY = "moss_layout"


def load_moss_layout(image: Path) -> dict[str, Any] | None:
    sidecar = image.with_suffix(".json")
    if not sidecar.is_file():
        return None
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Existing image JSON cannot be read; it was not changed.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Existing image JSON is not an object; it was not changed.")
    layout = payload.get(MOSS_LAYOUT_KEY)
    if layout is None:
        return None
    compile_layout(layout)
    return layout


def save_moss_layout(image: Path, layout: dict[str, Any]) -> None:
    compile_layout(layout)
    sidecar = image.with_suffix(".json")
    if sidecar.exists():
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("Existing image JSON cannot be read; it was not changed.") from exc
        if not isinstance(payload, dict):
            raise ValueError("Existing image JSON is not an object; it was not changed.")
    else:
        payload = {}
    payload[MOSS_LAYOUT_KEY] = layout
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(sidecar.parent),
                                         prefix=".gpm-moss-", suffix=".tmp", delete=False) as file:
            temp_path = Path(file.name)
            json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.flush()
        os.replace(temp_path, sidecar)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass

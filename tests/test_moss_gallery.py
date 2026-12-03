import importlib
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "gpm_moss_gallery_testpkg"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT)]
    sys.modules[PACKAGE] = package
gallery = importlib.import_module(PACKAGE + ".gpm_moss_gallery_node")


def draft():
    return {"width": 1024, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy",
            "summary": {"caption": "A scene"}, "items": [
                {"label": "object", "caption": "background", "bbox": [0, 0, 1024, 1024]},
                {"label": "character", "caption": "person", "bbox": [100, 20, 800, 950]}]}


def test_save_preserves_other_fields_and_item_order(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    sidecar = image.with_suffix(".json")
    sidecar.write_text(json.dumps({"sdxl_person": "preserve", "future": {"x": 1}}), encoding="utf-8")
    gallery.save_moss_layout(image, draft())
    saved = json.loads(sidecar.read_text(encoding="utf-8"))
    assert saved["sdxl_person"] == "preserve" and saved["future"] == {"x": 1}
    assert [item["caption"] for item in gallery.load_moss_layout(image)["items"]] == ["background", "person"]
    assert not list(tmp_path.glob(".gpm-moss-*.tmp"))


def test_invalid_existing_json_is_never_overwritten(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    sidecar = image.with_suffix(".json")
    sidecar.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        gallery.save_moss_layout(image, draft())
    assert sidecar.read_text(encoding="utf-8") == "{broken"


def test_invalid_layout_is_never_saved(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    data = draft()
    data["items"][0]["bbox"] = [0, 0, 1025, 1024]
    with pytest.raises(ValueError):
        gallery.save_moss_layout(image, data)
    assert not image.with_suffix(".json").exists()


def test_missing_moss_data_is_empty(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    assert gallery.load_moss_layout(image) is None


def test_gallery_outputs_compiled_layout_and_preserves_editable_form(monkeypatch):
    monkeypatch.setattr(gallery.GPMGalleryBrowser, "execute", lambda *args: {
        "ui": {"gpm_selected_image_rel": ["image.png"]}, "result": ("image", "", "")})
    node = gallery.GPMMOSSGalleryBrowser()
    text = json.dumps(draft())
    result = node.execute("root", "", "image.png", 3, "MANUAL", text)
    image, prompt, editable, width, height = result["result"]
    assert image == "image" and json.loads(editable) == draft()
    assert (width, height) == (1024, 1024)
    compiled = json.loads(prompt)
    assert compiled["bbox_coord_space"] == "abs_centralized"
    assert [item["caption"] for item in compiled["items"]] == ["background", "person"]


def test_canvas_outputs_follow_selected_layout_in_sequential_mode(monkeypatch):
    monkeypatch.setattr(gallery.GPMGalleryBrowser, "execute", lambda *args: {
        "ui": {"gpm_selected_image_rel": ["next.png"]}, "result": ("image", "", "")})
    selected = draft()
    selected["width"] = 1536
    monkeypatch.setattr(gallery, "_resolve_image_path", lambda *args: "next.png")
    monkeypatch.setattr(gallery, "load_moss_layout", lambda image: selected)
    result = gallery.GPMMOSSGalleryBrowser().execute("root", "", "first.png", 3, "SEQUENTIAL", json.dumps(draft()))
    assert result["result"][3:] == (1536, 1024)
    assert json.loads(result["result"][1])["items"][0]["bbox"] == [-512, -768, 512, 256]


def test_unscanned_image_canvas_matches_editor():
    image = types.SimpleNamespace(shape=(1, 1200, 800, 3))
    assert gallery._default_canvas(image) == (832, 1248)

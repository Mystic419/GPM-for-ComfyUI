import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("gpm_moss_layout_test", Path(__file__).parents[1] / "gpm_moss_layout.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)


def draft():
    return {"width": 1536, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy",
            "summary": {"caption": "Cup and title", "canvas": "single"},
            "items": [{"label": "object", "caption": "cup", "bbox": [176, 224, 800, 864]},
                      {"label": "text", "caption": "title", "text": "Hello\nworld", "bbox": [928, 272, 1408, 448]}]}


def test_official_example_conversion_preserves_text_and_order():
    source = draft()
    result = layout.compile_layout(source)
    assert result["items"][0]["bbox"] == [-288, -592, 352, 32]
    assert result["items"][1]["bbox"] == [-240, 160, -64, 640]
    assert result["items"][1]["text"] == "Hello\nworld"
    assert result["bbox_coord_space"] == "abs_centralized" and result["bbox_format"] == "yxyx"
    assert "width" not in result and source["items"][0]["bbox"] == [176, 224, 800, 864]


def test_fractional_edges_expand_and_reordered_items_stay_reordered():
    source = draft()
    source["items"].reverse()
    source["items"][0]["bbox"] = [0.1, 1.2, 40.01, 60.99]
    result = layout.compile_layout(source)
    assert result["items"][0]["label"] == "text"
    assert result["items"][0]["bbox"] == [-511, -768, -451, -727]


@pytest.mark.parametrize("change", ["size", "bounds", "extra", "text", "nan", "empty"])
def test_invalid_layout_is_rejected(change):
    source = draft()
    if change == "size": source["width"] = 1000
    if change == "bounds": source["items"][0]["bbox"] = [1, 2, 9999, 5]
    if change == "extra": source["items"][0]["id"] = 1
    if change == "text": del source["items"][1]["text"]
    if change == "nan": source["items"][0]["bbox"][0] = float("nan")
    if change == "empty": source["items"] = []
    with pytest.raises(ValueError):
        layout.compile_layout(source)


def test_duplicate_json_fields_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        layout.compile_layout_json('{"width": 16, "width": 32}')


def test_qwen_grounding_to_editable_pixels_then_model_coordinates():
    response = {"summary": "A cup", "items": [{"label": "object", "caption": "cup",
                                                  "bbox_2d": [100, 200, 500, 800]}]}
    draft_layout = layout.grounded_response_to_draft(response, 1600, 1008)
    assert draft_layout["items"][0]["bbox"] == [160, 201.6, 800, 806.4]
    assert draft_layout["bbox_coord_space"] == "abs" and draft_layout["bbox_format"] == "xyxy"
    assert layout.compile_layout(draft_layout)["items"][0]["bbox"] == [-303, -640, 303, 0]


def test_qwen_grounding_rejects_invalid_box_without_writing():
    response = {"summary": "A cup", "items": [{"label": "object", "caption": "cup",
                                                  "bbox_2d": [0, 0, 1001, 1000]}]}
    with pytest.raises(ValueError):
        layout.grounded_response_to_draft(response, 1024, 1024)

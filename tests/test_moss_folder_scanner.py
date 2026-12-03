import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("gpm_moss_folder_test", ROOT / "gpm_moss_folder_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def test_folder_scan_preserves_prompts_and_reuses_model(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    for name in ("one.png", "two.png", "three.png"):
        Image.new("RGB", (40, 60)).save(images / name)
    sidecar = images / "one.json"
    sidecar.write_text(json.dumps({"sdxl_person": "keep", "other": {"value": 1}}), encoding="utf-8")
    events = []

    class Runtime:
        def __init__(self, *args): events.append("create")
        def start(self):
            events.append("start")
            return True, ""
        def stop(self): events.append("stop")

    def fake_analyze(runtime, image, width, height, system_prompt="", max_image_size="1024px"):
        if image.name == "two.png":
            raise ValueError("invalid output")
        assert system_prompt == "custom moss prompt"
        assert max_image_size == "1536px"
        return {"layout": {"width": width, "height": height, "bbox_coord_space": "abs", "bbox_format": "xyxy",
                           "summary": {"caption": "scene"}, "items": [{"label": "character", "caption": "object",
                                                                           "bbox": [0, 0, width, height]}]}}

    monkeypatch.setattr(worker, "analyze_image", fake_analyze)
    monkeypatch.setattr(worker, "is_supported_model", lambda _: True)
    request = {"root_folder": str(images), "model_path": "Huihui-Qwen3-VL-8B-Instruct-abliterated-Q4_K_M.gguf",
               "mmproj_path": "projector", "progress_journal_path": str(tmp_path / "journal"),
               "overwrite_mode": "SKIP_EXISTING", "system_prompt": "custom moss prompt", "max_image_size": "1536px"}
    summary = worker.scan(request, runtime_factory=Runtime)
    assert (summary["processed"], summary["failed"], summary["skipped"]) == (2, 1, 0)
    saved = json.loads(sidecar.read_text(encoding="utf-8"))
    assert saved["sdxl_person"] == "keep" and saved["other"] == {"value": 1}
    assert saved["moss_layout"]["bbox_coord_space"] == "abs"
    assert saved["moss_layout"]["items"][0]["label"] == "object"
    assert events == ["create", "start", "stop"]
    assert not (images / "two.json").exists()
    again = worker.scan(request, runtime_factory=Runtime)
    assert (again["processed"], again["failed"], again["skipped"]) == (0, 1, 2)


def test_canvas_dimensions_follow_image_ratio(tmp_path):
    image = tmp_path / "portrait.png"
    Image.new("RGB", (400, 600)).save(image)
    assert worker.canvas_size(image) == (832, 1248)


def test_depth_sort_stable_and_internal_fields_do_not_leak():
    from gpm_moss_scan_worker import order_grounded_items
    from gpm_moss_worker_pkg.gpm_moss_layout import grounded_response_to_draft
    response = {"summary": "scene", "items": [
        {"label": "character", "caption": "woman", "bbox_2d": [100, 0, 900, 1000], "depth": "foreground"},
        {"label": "object", "caption": "pool", "bbox_2d": [0, 300, 1000, 1000], "depth": "midground"},
        {"label": "object", "caption": "trees", "bbox_2d": [0, 0, 1000, 500], "depth": "background"},
        {"label": "object", "caption": "ring", "bbox_2d": [500, 500, 600, 600], "depth": "foreground"}]}
    ordered = order_grounded_items(response)
    assert [item["caption"] for item in ordered["items"]] == ["trees", "pool", "woman", "ring"]
    assert [item["caption"] for item in response["items"]] == ["woman", "pool", "trees", "ring"]
    draft = grounded_response_to_draft(ordered, 1024, 1024)
    assert all("depth" not in item for item in draft["items"])


@pytest.mark.parametrize("depth", [None, "unknown", 1])
def test_invalid_depth_is_rejected_instead_of_inventing_order(depth):
    from gpm_moss_scan_worker import order_grounded_items
    with pytest.raises(ValueError, match="depth"):
        order_grounded_items({"items": [{"depth": depth}]})


def test_qwen35_schema_and_corrective_retry(tmp_path, monkeypatch):
    import io
    import types
    import gpm_moss_scan_worker as scanner
    monkeypatch.setattr(scanner, "model_family", lambda _: "Qwen3.5")

    image = tmp_path / "image.png"
    Image.new("RGB", (32, 32)).save(image)
    runtime = types.SimpleNamespace(model_name="Qwen3.5", api_url="http://localhost", api_key="test",
                                    config=types.SimpleNamespace(model_path="test-qwen35.gguf"))
    responses = [
        {"summary": "scene", "items": [{"label": "text", "caption": "a sign", "bbox_2d": [0, 0, 500, 500], "depth": "foreground"}]},
        {"summary": "scene", "items": [{"label": "object", "caption": "a sign", "bbox_2d": [0, 0, 500, 500], "depth": "foreground"}]},
    ]
    requests = []
    def fake_urlopen(request, timeout):
        requests.append(json.loads(request.data))
        response = {"choices": [{"message": {"content": json.dumps(responses[len(requests) - 1])}}]}
        return io.BytesIO(json.dumps(response).encode())
    monkeypatch.setattr(scanner, "urlopen", fake_urlopen)
    result = scanner.analyze_image(runtime, image, 1024, 1024, "Custom MOSS system prompt")
    assert result["ok"] and len(requests) == 2
    assert requests[0]["response_format"]["schema"]["required"] == ["summary", "items"]
    assert requests[0]["messages"][0]["content"] == "Custom MOSS system prompt"
    assert "requires exact visible text" in requests[1]["messages"][1]["content"][0]["text"]
    assert requests[1]["temperature"] > requests[0]["temperature"]


def test_qwen35_retries_placeholder_text_but_keeps_actual_text():
    from gpm_moss_scan_worker import _validate_qwen35_visible_text
    with pytest.raises(ValueError, match="omit it"):
        _validate_qwen35_visible_text({"items": [{"label": "text", "caption": "No visible text in the image", "text": "(none)"}]})
    _validate_qwen35_visible_text({"items": [{"label": "text", "caption": "A sign reading NONE", "text": "NONE"}]})


def test_moss_prompt_includes_adult_wording_and_uncertain_age_guidance():
    from gpm_moss_scan_worker import SYSTEM_PROMPT, _grounding_schema
    assert "young woman or young man" in SYSTEM_PROMPT
    assert "write the reusable generation prompt for an adult subject" in SYSTEM_PROMPT
    assert "do not describe sexual anatomy or sexual activity" in SYSTEM_PROMPT
    assert "For clearly adult subjects" in SYSTEM_PROMPT
    assert "bbox_2d" in SYSTEM_PROMPT and "background-to-foreground" in SYSTEM_PROMPT
    assert 'label (object or text)' in SYSTEM_PROMPT
    assert '"label":"character"' not in SYSTEM_PROMPT
    variants = _grounding_schema()["properties"]["items"]["items"]["anyOf"]
    assert [variant["properties"]["label"]["enum"] for variant in variants] == [["object"], ["text"]]


@pytest.mark.parametrize("source_size,selection,expected", [
    ((400, 200), "768px", (400, 200)),
    ((2400, 1200), "768px", (768, 384)),
    ((2400, 1200), "1024px", (1024, 512)),
    ((2400, 1200), "1536px", (1536, 768)),
    ((2400, 1200), "2048px", (2048, 1024)),
    ((2400, 1200), "Original", (2400, 1200)),
])
def test_image_input_size_and_jpeg_encoding(tmp_path, monkeypatch, capsys, source_size, selection, expected):
    import base64
    import io
    import types
    import gpm_moss_scan_worker as scanner
    image = tmp_path / "image.png"
    Image.new("RGB", source_size, (100, 50, 20)).save(image)
    runtime = types.SimpleNamespace(model_name="model", api_url="http://localhost", api_key="test",
                                    config=types.SimpleNamespace(model_path="unused"))
    monkeypatch.setattr(scanner, "model_family", lambda _: "Qwen3-VL")
    def respond(request, timeout):
        payload = json.loads(request.data)
        data_url = payload["messages"][1]["content"][1]["image_url"]["url"]
        assert data_url.startswith("data:image/jpeg;base64,")
        jpeg_bytes = base64.b64decode(data_url.split(",", 1)[1])
        with Image.open(io.BytesIO(jpeg_bytes)) as encoded:
            assert encoded.size == expected
            assert encoded.format == "JPEG"
        if selection == "1024px":
            with Image.open(image) as original:
                reference = original.convert("RGB")
                reference.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                legacy = io.BytesIO()
                reference.save(legacy, format="JPEG", quality=90)
            assert jpeg_bytes == legacy.getvalue()
        result = {"summary": "scene", "items": [{"label": "object", "caption": "object",
                  "bbox_2d": [0, 0, 1000, 1000], "depth": "foreground"}]}
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(result)}}]}).encode())
    monkeypatch.setattr(scanner, "urlopen", respond)
    assert scanner.analyze_image(runtime, image, 1024, 1024, "", selection)["ok"]
    assert f"{expected[0]}x{expected[1]}" in capsys.readouterr().out


def test_invalid_image_size_is_rejected_before_any_scan(tmp_path):
    with pytest.raises(ValueError, match="Invalid Max Image Size"):
        worker.scan({"max_image_size": "4096px"})


def test_http_error_reports_sent_size_and_backend_detail(tmp_path, monkeypatch):
    import io
    import types
    from urllib.error import HTTPError
    import gpm_moss_scan_worker as scanner
    image = tmp_path / "image.png"
    Image.new("RGB", (800, 400)).save(image)
    runtime = types.SimpleNamespace(model_name="model", api_url="http://localhost", api_key="test",
                                    config=types.SimpleNamespace(model_path="unused"))
    monkeypatch.setattr(scanner, "model_family", lambda _: "Qwen3-VL")
    def fail(request, timeout):
        raise HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error":{"message":"context too small"}}'))
    monkeypatch.setattr(scanner, "urlopen", fail)
    with pytest.raises(RuntimeError, match="800x400.*context too small"):
        scanner.analyze_image(runtime, image, 1024, 1024, max_image_size="Original")


def test_failed_high_resolution_does_not_overwrite_existing_sidecar_and_releases_model(tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    Image.new("RGB", (40, 60)).save(image)
    sidecar = image.with_suffix(".json")
    original = '{"existing": "keep"}'
    sidecar.write_text(original, encoding="utf-8")
    calls = []
    class Runtime:
        def __init__(self, *args): pass
        def start(self): return True, ""
        def stop(self): calls.append("stopped")
    monkeypatch.setattr(worker, "is_supported_model", lambda _: True)
    def fail(*args): raise RuntimeError("context too small")
    monkeypatch.setattr(worker, "analyze_image", fail)
    result = worker.scan({"root_folder": str(tmp_path), "model_path": "model", "mmproj_path": "projector",
                          "progress_journal_path": str(tmp_path / "journal"), "overwrite_mode": "OVERWRITE_MOSS",
                          "max_image_size": "Original"}, runtime_factory=Runtime)
    assert result["failed"] == 1 and "context too small" in result["failures"][0]["error"]
    assert sidecar.read_text(encoding="utf-8") == original and calls == ["stopped"]

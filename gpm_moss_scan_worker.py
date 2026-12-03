"""Isolated single-image Qwen3 grounding worker for the MOSS analyzer."""
from __future__ import annotations

import json
import base64
import io
import os
import sys
import types
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from PIL import Image, ImageOps

PACKAGE = "gpm_moss_worker_pkg"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parent)]
sys.modules[PACKAGE] = package

from gpm_moss_worker_pkg.gpm_moss_layout import compile_layout, grounded_response_to_draft
from gpm_moss_worker_pkg.gpm_vlm_internal_worker import _start_parent_watchdog
from gpm_moss_worker_pkg.gpm_vlm_runtime_api import _extract_json_object
from gpm_moss_worker_pkg.gpm_vlm_runtime_internal import GPMInternalRuntimeConfig
from gpm_moss_worker_pkg.gpm_vlm_runtime_qwen3 import GPMQwen3Runtime, is_supported_model, model_family
from gpm_moss_worker_pkg.gpm_vlm_prompt_presets import MOSS_SYSTEM_PROMPT
from gpm_moss_worker_pkg.gpm_moss_image_size import DEFAULT_IMAGE_SIZE, image_size_limit
SYSTEM_PROMPT = MOSS_SYSTEM_PROMPT  # Backward-compatible name for integrations.





def _grounding_schema():
    """Constrain response structure; semantic geometry is still validated in code."""
    def item_schema(labels, text_required=False):
        properties = {
            "label": {"type": "string", "enum": labels},
            "caption": {"type": "string", "minLength": 1},
            "bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            "depth": {"type": "string", "enum": ["background", "midground", "foreground"]},
        }
        if text_required:
            properties["text"] = {"type": "string", "minLength": 1}
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    return {"type": "object", "properties": {
        "summary": {"type": "string", "minLength": 1},
        "items": {"type": "array", "minItems": 1, "items": {"anyOf": [
            item_schema(["object"]), item_schema(["text"], True)]}},
    }, "required": ["summary", "items"], "additionalProperties": False}


def order_grounded_items(response: dict) -> dict:
    """Sort new detections by their temporary depth class, preserving ties."""
    if not isinstance(response, dict) or not isinstance(response.get("items"), list):
        raise ValueError("Model did not return an items array with depth classifications")
    ranks = {"background": 0, "midground": 1, "foreground": 2}
    decorated = []
    for item in response["items"]:
        if not isinstance(item, dict):
            raise ValueError("Model returned an invalid item")
        depth = item.get("depth")
        if not isinstance(depth, str) or depth.strip().casefold() not in ranks:
            raise ValueError("Every detected item needs a background, midground, or foreground depth")
        clean = dict(item)
        del clean["depth"]
        decorated.append((ranks[depth.strip().casefold()], clean))
    return {**response, "items": [item for _, item in sorted(decorated, key=lambda pair: pair[0])]}


def _validate_qwen35_visible_text(response: dict) -> None:
    """Reject placeholders presented as text so the model can retry."""
    for item in response.get("items", []):
        if item.get("label") != "text":
            continue
        text = str(item.get("text", "")).strip().casefold()
        caption = str(item.get("caption", "")).strip().casefold()
        placeholders = {"(none)", "none", "n/a", "(n/a)", "???", "?", "unreadable", "illegible", "logo", "text"}
        if text in placeholders and any(word in caption for word in ("no visible text", "no readable text", "not visible", "not clearly legible", "unreadable", "illegible", "indistinct")):
            raise ValueError("Text item describes missing or unreadable text; omit it unless exact characters are visible")


def analyze(request: dict) -> dict:
    model = Path(request["model_path"])
    if not is_supported_model(model):
        raise ValueError("MOSS image analysis requires a supported Qwen3-VL or Qwen3.5 model")
    image = Path(request["image_path"])
    if not image.is_file():
        raise ValueError("image file was not found")
    config = GPMInternalRuntimeConfig(model_path=str(model), mmproj_path=str(request["mmproj_path"]),
                                      n_ctx=4096, n_gpu_layers=-1, batch_size=512, max_tokens=2048)
    runtime = GPMQwen3Runtime(str(request.get("model_name", model.name)), config)
    try:
        ok, error = runtime.start()
        if not ok:
            raise RuntimeError(error)
        return analyze_image(runtime, image, int(request["width"]), int(request["height"]), request.get("system_prompt", ""))
    finally:
        runtime.stop()


def analyze_image(runtime: GPMQwen3Runtime, image: Path, width: int, height: int, system_prompt: str = "", max_image_size: str = DEFAULT_IMAGE_SIZE) -> dict:
    limit = image_size_limit(max_image_size)
    with Image.open(image) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        if limit is not None:
            rgb.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        input_width, input_height = rgb.size
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=90)
    print(f"[GPM MOSS] VLM image input: {ascii(image.name)} {input_width}x{input_height} (max {max_image_size})", flush=True)
    data_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    payload = {"model": runtime.model_name, "temperature": 0.1, "max_tokens": 2048,
               "messages": [{"role": "system", "content": system_prompt or MOSS_SYSTEM_PROMPT},
                            {"role": "user", "content": [
                                {"type": "text", "text": "Describe and locate the main visible subjects and objects."},
                                {"type": "image_url", "image_url": {"url": data_url}}]}]}
    is_qwen35 = model_family(Path(runtime.config.model_path)) == "Qwen3.5"
    if is_qwen35:
        payload["response_format"] = {"type": "json_object", "schema": _grounding_schema()}
        payload["messages"][1]["content"][0]["text"] = (
            "Describe the image and locate each clearly visible main subject and important background and foreground object. "
            "Include all significant objects, not just one. Use a separate box for each. "
            "Only include a text item when actual readable characters appear; never use placeholders such as none or question marks. "
            "Coordinates must enclose each described object. Order from background to foreground.")
    last_error = ""
    for attempt in range(3):
        if is_qwen35 and attempt:
            payload["temperature"] = 0.2 + 0.1 * attempt
            payload["messages"][1]["content"][0]["text"] = (
                "Describe and locate the main visible subjects and objects. "
                f"The previous response failed validation: {last_error}. "
                "Return a complete corrected JSON object. Every box must be ordered x0,y0,x1,y1 "
                "within 0..1000. Use text labels only for actual readable text and include the exact text.")
        try:
            http = Request(runtime.api_url + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                           headers={"Content-Type": "application/json", "Authorization": "Bearer " + runtime.api_key})
            with urlopen(http, timeout=3600) as response:
                content = json.load(response)["choices"][0]["message"]["content"]
            parsed = order_grounded_items(_extract_json_object(content))
            if is_qwen35:
                _validate_qwen35_visible_text(parsed)
            draft = grounded_response_to_draft(parsed, width, height)
            return {"ok": True, "layout": draft, "prompt": compile_layout(draft)}
        except HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", errors="replace")
            try:
                payload_error = json.loads(detail).get("error", {})
                detail = payload_error.get("message", detail) if isinstance(payload_error, dict) else str(payload_error)
            except (ValueError, AttributeError):
                pass
            raise RuntimeError(f"VLM request failed for {input_width}x{input_height} input (HTTP {exc.code}): {detail or exc.reason}") from exc
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            last_error = str(exc)
    raise ValueError(f"Model did not return a valid MOSS layout after three attempts: {last_error}")

def main() -> int:
    os.environ["GPM_INTERNAL_WORKER_PROCESS"] = "1"
    request_file, result_file = map(Path, sys.argv[1:3])
    try:
        request = json.loads(request_file.read_text(encoding="utf-8"))
        _start_parent_watchdog(int(request.get("parent_process_id", 0)))
        result = analyze(request)
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    result_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

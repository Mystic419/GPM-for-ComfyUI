from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

from PIL import Image, UnidentifiedImageError

from .gpm_vlm_presets import get_preset_generation_settings
from .gpm_vlm_runtime_base import GPMVLMRuntime, RUNTIME_MODE_API


def _build_user_prompt(preset: dict[str, Any]) -> str:
    family = str(preset.get("family", "SDXL"))
    ban_list = preset.get("ban_list", [])
    ban_text = ""
    if isinstance(ban_list, list) and ban_list:
        joined = ", ".join([str(item).strip() for item in ban_list if str(item).strip()])
        if joined:
            ban_text = f"Avoid these terms if possible: {joined}."

    return (
        f"Generate prompts for family '{family}'. "
        "Describe only what is clearly visible in this exact image; do not use generic assumptions or stock caption patterns. "
        "If there is no clear person/subject, return person_prompt as an empty string. "
        "If there is no clear environment/background, return scene_prompt as an empty string. "
        "Return strict JSON only with keys person_prompt and scene_prompt. "
        "Do not return markdown or extra keys. Keep output reusable and structured. "
        f"{ban_text}"
    ).strip()


def _image_to_data_url(image_path: Path, max_side: int = 2048, jpeg_quality: int = 90) -> str:
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        longest_side = max(width, height)
        if longest_side > max_side:
            scale = max_side / float(longest_side)
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match is None:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _normalize_model_prompts(payload: dict[str, Any], family: str) -> tuple[str, str]:
    family_to_json_fields: dict[str, tuple[str, str]] = {
        "SDXL": ("sdxl_person", "sdxl_scene"),
        "Pony": ("pony_person", "pony_scene"),
        "Natural Language": ("natural_person", "natural_scene"),
    }
    person_key, scene_key = family_to_json_fields.get(family, ("person_prompt", "scene_prompt"))
    person_candidates = [person_key, "person_prompt", "person", "subject", "prompt_person"]
    scene_candidates = [scene_key, "scene_prompt", "scene", "background", "prompt_scene"]

    person_prompt = ""
    for key in person_candidates:
        value = payload.get(key)
        if isinstance(value, str):
            person_prompt = value.strip()
            if person_prompt:
                break

    scene_prompt = ""
    for key in scene_candidates:
        value = payload.get(key)
        if isinstance(value, str):
            scene_prompt = value.strip()
            if scene_prompt:
                break

    return person_prompt, scene_prompt


def clean_split_prompts(person_prompt: str, scene_prompt: str, family: str) -> tuple[str, str]:
    person_text = str(person_prompt or "").strip()
    scene_text = str(scene_prompt or "").strip()
    family_name = str(family or "").strip()

    def _split_fragments(text: str) -> list[str]:
        if not text:
            return []
        return [fragment.strip() for fragment in text.split(",") if fragment.strip()]

    person_fragments = _split_fragments(person_text)
    scene_fragments = _split_fragments(scene_text)
    if family_name == "Natural Language":
        scene_markers = (
            "the setting",
            "the scene",
            "the background",
            "room",
            "interior",
            "outdoor",
            "street",
            "landscape",
            "architecture",
            "chandelier",
            "curtains",
            "furniture",
            "table",
            "floor",
            "wall",
            "window",
        )
        person_markers = (
            "woman",
            "man",
            "person",
            "character",
            "subject",
        )
        clauses = [part.strip() for part in re.split(r"(?<=[.!?])\s+", person_text) if part.strip()]
        kept_clauses: list[str] = []
        for clause in clauses:
            lowered = clause.casefold()
            has_scene = any(marker in lowered for marker in scene_markers)
            has_person = any(marker in lowered for marker in person_markers) or bool(
                re.search(r"\b(?:she|he|they|her|his|their)\b", lowered)
            )
            if has_scene and not has_person:
                continue
            kept_clauses.append(clause)
        return " ".join(kept_clauses), scene_text

    if family_name != "SDXL":
        return ", ".join(person_fragments), ", ".join(scene_fragments)

    scene_terms_for_person = (
        "background",
        "setting",
        "courtyard",
        "architecture",
        "archway",
        "arches",
        "wall",
        "walls",
        "room",
        "street",
        "outdoor",
        "indoor",
        "sky",
        "sunlight",
        "lighting",
        "scenery",
        "landscape",
        "furniture",
        "table",
        "chair",
        "chandelier",
        "window",
        "door",
    )
    person_terms_for_scene = (
        "woman",
        "man",
        "girl",
        "boy",
        "person",
        "character",
        "hair",
        "dress",
        "gown",
        "hat",
        "necklace",
        "pose",
        "expression",
        "looking at viewer",
        "face",
        "eyes",
    )

    def _filter_fragments(fragments: list[str], blocked_terms: tuple[str, ...]) -> list[str]:
        kept: list[str] = []
        for fragment in fragments:
            lower_fragment = fragment.casefold()
            if any(term in lower_fragment for term in blocked_terms):
                continue
            kept.append(fragment)
        return kept

    cleaned_person = _filter_fragments(person_fragments, scene_terms_for_person)
    cleaned_scene = _filter_fragments(scene_fragments, person_terms_for_scene)
    return ", ".join(cleaned_person), ", ".join(cleaned_scene)


def _sanitize_person_prompt_if_environment_only(person_prompt: str) -> str:
    text = str(person_prompt or "").strip()
    if not text:
        return ""

    lower_text = text.casefold()
    person_terms = {
        "man",
        "woman",
        "boy",
        "girl",
        "person",
        "character",
        "male",
        "female",
    }
    if any(re.search(rf"\b{re.escape(term)}\b", lower_text) for term in person_terms):
        return text

    environment_terms = {
        "room",
        "bedroom",
        "street",
        "alley",
        "interior",
        "exterior",
        "building",
        "ceiling",
        "wall",
        "floor",
        "window",
        "table",
        "chair",
    }
    if any(re.search(rf"\b{re.escape(term)}\b", lower_text) for term in environment_terms):
        return ""

    return text


def generate_with_openai_compatible_api(
    api_url: str,
    model_name: str,
    timeout_seconds: int,
    image_path: Path,
    preset: dict[str, Any],
    api_key: str = "",
) -> tuple[str, str, str]:
    temperature, top_p, max_tokens = get_preset_generation_settings(preset)
    try:
        image_data_url = _image_to_data_url(image_path)
    except UnidentifiedImageError as exc:
        return "", "", f"image decode error: {exc}"
    except Exception as exc:
        return "", "", f"image encode error: {exc}"

    payload = {
        "model": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": str(preset.get("system_prompt", "")).strip()},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _build_user_prompt(preset)},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            },
        ],
    }

    encoded_payload = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request_obj = urllib_request.Request(
        str(api_url).strip(),
        data=encoded_payload,
        method="POST",
        headers=headers,
    )

    try:
        with urllib_request.urlopen(request_obj, timeout=max(1, int(timeout_seconds))) as response:
            response_bytes = response.read()
    except urllib_error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = ""
        return "", "", f"backend HTTP error {exc.code}: {body[:600]}"
    except urllib_error.URLError as exc:
        return "", "", f"backend connection error: {exc.reason}"
    except Exception as exc:
        return "", "", f"backend request failed: {exc}"

    try:
        parsed = json.loads(response_bytes.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return "", "", f"backend response JSON decode failed: {exc}"

    try:
        content = parsed["choices"][0]["message"]["content"]
    except Exception:
        return "", "", "backend response format was not recognized"

    if isinstance(content, list):
        content = "\n".join(
            str(part.get("text", "")).strip()
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()

    output_payload = _extract_json_object(str(content))
    if output_payload is None:
        return "", "", f"backend did not return strict JSON: {str(content)[:600]}"

    family = str(preset.get("family", "SDXL"))
    person_prompt, scene_prompt = _normalize_model_prompts(output_payload, family)
    person_prompt, scene_prompt = clean_split_prompts(person_prompt, scene_prompt, family)
    person_prompt = _sanitize_person_prompt_if_environment_only(person_prompt)
    return person_prompt, scene_prompt, ""


class GPMGGUFAPIRuntime(GPMVLMRuntime):
    runtime_mode = RUNTIME_MODE_API

    def __init__(self, api_url: str, model_name: str, timeout_seconds: int):
        self.api_url = str(api_url).strip() or "http://127.0.0.1:1234/v1/chat/completions"
        self.model_name = str(model_name).strip()
        self.timeout_seconds = max(1, int(timeout_seconds))

    def generate(self, image_path: Path, preset: dict[str, Any]) -> tuple[str, str, str]:
        return generate_with_openai_compatible_api(
            api_url=self.api_url,
            model_name=self.model_name,
            timeout_seconds=self.timeout_seconds,
            image_path=image_path,
            preset=preset,
        )

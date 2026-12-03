"""Single-image proof of concept for MOSS layout analysis."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .gpm_vlm_model_discovery import discover_gguf_model_choices, discover_mmproj_choices, resolve_model_and_mmproj_paths
from .gpm_vlm_runtime_qwen3 import is_supported_model, model_family
from .gpm_vlm_scanner_internal_node import _raise_if_execution_interrupted, _stop_worker_process
from .gpm_vlm_prompt_choice_utils import preset_choice_pairs, preset_id_from_choice
from .gpm_vlm_prompt_presets import get_all_presets, get_preset_by_id
from .gpm_moss_image_size import IMAGE_SIZE_OPTIONS, DEFAULT_IMAGE_SIZE, image_size_limit


def _moss_preset_choices():
    ids = {p["id"] for p in get_all_presets() if p.get("family") == "moss"}
    pairs = [(key, label) for key, label in preset_choice_pairs() if key in ids]
    return [label for _, label in pairs] or ["MOSS"]


def _moss_model_choices():
    choices = [name for name in discover_gguf_model_choices() if is_supported_model(Path(name))]
    return sorted(choices, key=lambda name: (model_family(Path(name)) != "Qwen3-VL", name.casefold()))


def _moss_preset_prompt(choice):
    preset = get_preset_by_id(preset_id_from_choice(choice))
    if not preset or preset.get("family") != "moss":
        raise ValueError(f"MOSS preset '{choice}' was not found. Select a MOSS preset.")
    prompt = str(preset.get("system_prompt", "")).strip()
    if not prompt:
        raise ValueError("The selected MOSS preset has an empty system prompt.")
    terms = preset.get("ban_list", []) if preset.get("use_ban_list") else []
    if terms:
        prompt += "\n\nAvoid using these terms unless explicitly visible and necessary: " + ", ".join(terms) + "."
    return prompt


class GPMMOSSImageAnalyzer:
    @classmethod
    def INPUT_TYPES(cls):
        choices = _moss_model_choices()
        return {"required": {
            "image_path": ("STRING", {"default": ""}),
            "model_name": (choices or ["<no supported Qwen3 model found>"],),
            "mmproj_name": (discover_mmproj_choices(),),
            "width": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 16}),
            "height": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 16}),
            "prompt_preset": (_moss_preset_choices(), {"default": _moss_preset_choices()[0]}),
        }}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("layout_json", "moss_prompt", "status")
    FUNCTION = "run"
    CATEGORY = "GPM/MOSS"

    def run(self, image_path: str, model_name: str, mmproj_name: str, width: int, height: int, prompt_preset: str = "builtin-moss"):
        image = Path(str(image_path).strip()).expanduser().resolve()
        if not image.is_file():
            raise ValueError("Select an existing image file for MOSS analysis.")
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            raise ValueError("MOSS canvas dimensions must be positive multiples of 16.")
        model, projector, error = resolve_model_and_mmproj_paths(model_name, mmproj_name)
        if error or model is None or projector is None:
            raise ValueError(error or "Could not resolve the model and projector.")
        if not is_supported_model(model):
            raise ValueError("Select a supported Qwen3-VL or Qwen3.5 model.")
        request = {"image_path": str(image), "model_path": str(model), "mmproj_path": str(projector),
                   "model_name": model_name, "width": width, "height": height,
                   "system_prompt": _moss_preset_prompt(prompt_preset),
                   "parent_process_id": os.getpid()}
        worker = Path(__file__).with_name("gpm_moss_scan_worker.py")
        with tempfile.TemporaryDirectory(prefix="gpm_moss_", ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            source, output = root / "request.json", root / "result.json"
            source.write_text(json.dumps(request), encoding="utf-8")
            process = None
            try:
                with (root / "stderr.log").open("w", encoding="utf-8") as stderr:
                    process = subprocess.Popen([sys.executable, str(worker), str(source), str(output)],
                                               stdout=subprocess.DEVNULL, stderr=stderr)
                    while process.poll() is None:
                        _raise_if_execution_interrupted()
                        time.sleep(0.5)
                    process.wait()
            except BaseException:
                _stop_worker_process(process)
                raise
            if not output.is_file():
                error = (root / "stderr.log").read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError("MOSS analyzer worker did not return a result: " + error)
            result = json.loads(output.read_text(encoding="utf-8"))
            if not result.get("ok"):
                raise RuntimeError("MOSS image analysis failed: " + str(result.get("error", "unknown error")))
            layout = json.dumps(result["layout"], ensure_ascii=False, indent=2)
            prompt = json.dumps(result["prompt"], ensure_ascii=False, separators=(",", ":"))
            return layout, prompt, f"Analyzed image; found {len(result['layout']['items'])} layout item(s)."


class GPMMOSSFolderScanner:
    @classmethod
    def INPUT_TYPES(cls):
        choices = _moss_model_choices()
        return {"required": {
            "root_folder": ("STRING", {"default": ""}),
            "overwrite_mode": (["SKIP_EXISTING", "OVERWRITE_MOSS"],),
            "scan_limit": ("INT", {"default": 0, "min": 0, "max": 100000}),
            "model_name": (choices or ["<no supported Qwen3 model found>"],),
            "mmproj_name": (discover_mmproj_choices(),),
            "prompt_preset": (_moss_preset_choices(), {"default": _moss_preset_choices()[0]}),
            "max_image_size": (list(IMAGE_SIZE_OPTIONS), {"default": DEFAULT_IMAGE_SIZE}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("summary_json", "status_text")
    FUNCTION = "scan"
    OUTPUT_NODE = True
    CATEGORY = "GPM/MOSS"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def scan(self, root_folder: str, overwrite_mode: str, scan_limit: int, model_name: str, mmproj_name: str, prompt_preset: str = "builtin-moss", max_image_size: str = DEFAULT_IMAGE_SIZE):
        image_size_limit(max_image_size)
        folder = Path(str(root_folder).strip()).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError("Select an existing image folder.")
        model, projector, error = resolve_model_and_mmproj_paths(model_name, mmproj_name)
        if error or model is None or projector is None:
            raise ValueError(error or "Could not resolve the model and projector.")
        if not is_supported_model(model):
            raise ValueError("Select a supported Qwen3-VL or Qwen3.5 model.")
        worker = Path(__file__).with_name("gpm_moss_folder_worker.py")
        with tempfile.TemporaryDirectory(prefix="gpm_moss_folder_", ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            source, output, journal = root / "request.json", root / "result.json", root / "progress.jsonl"
            request = {"root_folder": str(folder), "model_path": str(model), "mmproj_path": str(projector),
                       "model_name": model_name, "overwrite_mode": overwrite_mode, "scan_limit": scan_limit,
                       "system_prompt": _moss_preset_prompt(prompt_preset),
                       "max_image_size": max_image_size,
                       "parent_process_id": os.getpid(), "progress_journal_path": str(journal)}
            source.write_text(json.dumps(request), encoding="utf-8")
            process = None
            try:
                with (root / "stderr.log").open("w", encoding="utf-8") as stderr:
                    process = subprocess.Popen([sys.executable, str(worker), str(source), str(output)],
                                               stdout=None, stderr=stderr)
                    last_change, last_size = time.monotonic(), 0
                    while process.poll() is None:
                        _raise_if_execution_interrupted()
                        time.sleep(0.5)
                        size = journal.stat().st_size if journal.exists() else 0
                        if size != last_size:
                            last_size, last_change = size, time.monotonic()
                        if time.monotonic() - last_change > 300:
                            _stop_worker_process(process)
                            break
                    process.wait()
            except BaseException:
                _stop_worker_process(process)
                raise
            if output.is_file():
                result = json.loads(output.read_text(encoding="utf-8"))
            else:
                events = []
                if journal.exists():
                    for line in journal.read_text(encoding="utf-8", errors="replace").splitlines():
                        try:
                            events.append(json.loads(line))
                        except ValueError:
                            pass
                terminal = {e.get("path") for e in events if e.get("kind") in {"processed", "skipped", "failed"}}
                active = next((e.get("path") for e in reversed(events)
                               if e.get("kind") == "started" and e.get("path") not in terminal), None)
                result = {"ok": False, "error": "MOSS worker stopped before finishing; existing results remain saved.",
                          "root_folder": str(folder), "total_found": next((e.get("total_found", 0) for e in events if e.get("kind") == "scan_start"), 0),
                          "processed": sum(e.get("kind") == "processed" for e in events),
                          "skipped": sum(e.get("kind") == "skipped" for e in events),
                          "failed": sum(e.get("kind") == "failed" for e in events) + bool(active),
                          "failures": [{"path": e["path"], "error": e.get("detail", "")} for e in events if e.get("kind") == "failed"]}
                if active:
                    result["failures"].append({"path": active, "error": "Worker stopped while analyzing; retry this image."})
            status = (f"Found {result.get('total_found', 0)} | Processed {result.get('processed', 0)} | "
                      f"Skipped {result.get('skipped', 0)} | Failed {result.get('failed', 0)}")
            if result.get("error"):
                status += " | " + str(result["error"])
            return json.dumps(result, ensure_ascii=False, indent=2), status

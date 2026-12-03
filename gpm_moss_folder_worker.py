"""Persistent isolated worker for folder-wide MOSS layout scanning."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

from PIL import Image, ImageOps

from gpm_moss_scan_worker import analyze_image, GPMQwen3Runtime, GPMInternalRuntimeConfig, is_supported_model, _start_parent_watchdog
from gpm_moss_worker_pkg.gpm_moss_storage import load_moss_layout, save_moss_layout
from gpm_moss_worker_pkg.gpm_moss_image_size import DEFAULT_IMAGE_SIZE, image_size_limit

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
RATIOS = (1, 2/3, 3/2, 3/4, 4/3, 9/16, 16/9, 21/9, 9/21)


def canvas_size(image: Path) -> tuple[int, int]:
    with Image.open(image) as source:
        width, height = ImageOps.exif_transpose(source).size
    ratio = width / height
    nearest = min(RATIOS, key=lambda candidate: abs(math.log(candidate / ratio)))
    step = lambda value: max(16, math.floor(value / 16 + 0.5) * 16)
    return step(math.sqrt(1048576 * nearest)), step(math.sqrt(1048576 / nearest))


def scan(request: dict, runtime_factory=GPMQwen3Runtime) -> dict:
    max_image_size = request.get("max_image_size", DEFAULT_IMAGE_SIZE)
    image_size_limit(max_image_size)
    root = Path(request["root_folder"]).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Invalid root folder.")
    model = Path(request["model_path"])
    if not is_supported_model(model):
        raise ValueError("Select a supported Qwen3-VL or Qwen3.5 model.")
    images = sorted((path for path in root.rglob("*") if path.is_file() and path.suffix.casefold() in EXTENSIONS),
                    key=lambda path: str(path).casefold())
    mode = request.get("overwrite_mode", "SKIP_EXISTING")
    if mode not in {"SKIP_EXISTING", "OVERWRITE_MOSS"}:
        raise ValueError("Invalid overwrite mode.")
    try:
        limit = max(0, int(request.get("scan_limit", 0)))
    except (TypeError, ValueError):
        raise ValueError("Invalid scan limit.")
    summary = {"ok": True, "error": "", "root_folder": str(root), "model_name": request.get("model_name", model.name),
               "total_found": len(images), "processed": 0, "skipped": 0, "failed": 0, "failures": [], "skipped_files": []}
    journal_path = Path(request["progress_journal_path"])

    def record(kind: str, path: Path, detail: str = "") -> None:
        with journal_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"kind": kind, "path": str(path), "detail": detail}, ensure_ascii=False) + "\n")

    with journal_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"kind": "scan_start", "path": str(root), "total_found": len(images)}) + "\n")

    runtime = None
    used_sidecars = set()
    attempted = 0
    try:
        for image in images:
            sidecar = str(image.with_suffix(".json")).casefold()
            if sidecar in used_sidecars:
                summary["failed"] += 1
                message = "Another image in this folder shares the same JSON filename."
                summary["failures"].append({"path": str(image), "error": message})
                record("failed", image, message)
                continue
            used_sidecars.add(sidecar)
            try:
                existing = load_moss_layout(image)
                if existing is not None and mode == "SKIP_EXISTING":
                    summary["skipped"] += 1
                    summary["skipped_files"].append({"path": str(image), "reason": "MOSS layout already exists"})
                    record("skipped", image, "MOSS layout already exists")
                    continue
                if limit and attempted >= limit:
                    break
                attempted += 1
                record("started", image)
                width, height = canvas_size(image)
                if runtime is None:
                    config = GPMInternalRuntimeConfig(model_path=str(model), mmproj_path=str(request["mmproj_path"]),
                                                      n_ctx=4096, n_gpu_layers=-1, batch_size=512, max_tokens=2048)
                    runtime = runtime_factory(str(request.get("model_name", model.name)), config)
                    ok, error = runtime.start()
                    if not ok:
                        raise RuntimeError("Model startup failed: " + error)
                result = analyze_image(runtime, image, width, height, request.get("system_prompt", ""), max_image_size)
                # The browser exposes Object and Text. Existing character
                # labels remain readable, while new folder scans use Object.
                for item in result["layout"]["items"]:
                    if item.get("label") == "character":
                        item["label"] = "object"
                save_moss_layout(image, result["layout"])
                summary["processed"] += 1
                record("processed", image)
            except Exception as exc:
                message = str(exc)
                summary["failed"] += 1
                summary["failures"].append({"path": str(image), "error": message})
                record("failed", image, message)
                if message.startswith("Model startup failed:"):
                    summary["ok"] = False
                    summary["error"] = message
                    break
    finally:
        if runtime is not None:
            runtime.stop()
    return summary


def main() -> int:
    os.environ["GPM_INTERNAL_WORKER_PROCESS"] = "1"
    source, output = map(Path, sys.argv[1:3])
    try:
        request = json.loads(source.read_text(encoding="utf-8"))
        _start_parent_watchdog(int(request.get("parent_process_id", 0)))
        result = scan(request)
    except Exception as exc:
        result = {"ok": False, "error": str(exc), "processed": 0, "skipped": 0, "failed": 0}
    output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

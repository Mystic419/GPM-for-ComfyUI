"""MOSS-specific gallery storage and node, independent of standard prompts."""
from __future__ import annotations

import json
import math

from aiohttp import web
from server import PromptServer

from .gpm_gallery_browser_node import GPMGalleryBrowser, _resolve_image_path
from .gpm_moss_layout import compile_layout
from .gpm_moss_storage import load_moss_layout, save_moss_layout


def _default_canvas(image):
    """Match the editor's approximately one-megapixel canvas for an unscanned image."""
    height, width = image.shape[1:3]
    ratio = width / height
    ratios = (1, 2/3, 3/2, 3/4, 4/3, 9/16, 16/9, 21/9, 9/21)
    nearest = min(ratios, key=lambda value: abs(math.log(value / ratio)))
    step = lambda value: max(16, math.floor(value / 16 + 0.5) * 16)
    return step(math.sqrt(1048576 * nearest)), step(math.sqrt(1048576 / nearest))

class GPMMOSSGalleryBrowser(GPMGalleryBrowser):
    @classmethod
    def INPUT_TYPES(cls):
        common = GPMGalleryBrowser.INPUT_TYPES()
        required = common["required"]
        for name in ("person_prompt_text", "scene_prompt_text", "prompt_profile"):
            required.pop(name)
        required["layout_json"] = ("STRING", {"default": "", "multiline": True})
        return common

    @classmethod
    def IS_CHANGED(cls, root_folder, current_subfolder, selected_image_rel, visible_rows,
                   randomize_mode, layout_json, unique_id=""):
        if str(randomize_mode).upper() in {"SEQUENTIAL", "RANDOM", "ON"}:
            return float("nan")
        return (root_folder, current_subfolder, selected_image_rel, visible_rows, randomize_mode, layout_json)

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("image", "moss_prompt", "layout_json", "width", "height")

    def execute(self, root_folder, current_subfolder, selected_image_rel, visible_rows,
                randomize_mode, layout_json, unique_id=""):
        result = super().execute(root_folder, current_subfolder, selected_image_rel, visible_rows,
                                 "", "", "SDXL", randomize_mode, unique_id)
        ui = result["ui"]
        selected = ui["gpm_selected_image_rel"][0]
        text = str(layout_json or "")
        if str(randomize_mode).upper() in {"SEQUENTIAL", "RANDOM", "ON"}:
            image = _resolve_image_path(root_folder, selected)
            loaded = load_moss_layout(image) if image is not None else None
            text = json.dumps(loaded, ensure_ascii=False) if loaded else ""
        prompt = ""
        if text.strip():
            try:
                draft = json.loads(text)
                prompt = json.dumps(compile_layout(draft), ensure_ascii=False, separators=(",", ":"))
                width, height = draft["width"], draft["height"]
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid MOSS layout: {exc}") from exc
        else:
            width, height = _default_canvas(result["result"][0])
        ui["gpm_moss_layout"] = [text]
        result["result"] = (result["result"][0], prompt, text, width, height)
        return result


@PromptServer.instance.routes.get("/gpm/moss/layout")
async def get_moss_layout(request: web.Request):
    image = _resolve_image_path(request.rel_url.query.get("root_folder", ""),
                                request.rel_url.query.get("image_rel_path", ""))
    if image is None:
        return web.json_response({"ok": False, "error": "No valid image selected."}, status=400)
    try:
        return web.json_response({"ok": True, "layout": load_moss_layout(image)})
    except ValueError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


@PromptServer.instance.routes.post("/gpm/moss/layout")
async def post_moss_layout(request: web.Request):
    try:
        data = await request.json()
        image = _resolve_image_path(str(data.get("root_folder", "")), str(data.get("image_rel_path", "")))
        if image is None:
            raise ValueError("No valid image selected.")
        save_moss_layout(image, data.get("layout"))
        return web.json_response({"ok": True})
    except (ValueError, TypeError, OSError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)

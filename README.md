# Gallery Prompt Manager

Gallery Prompt Manager (GPM) is a ComfyUI custom-node pack for turning image folders into reusable prompt assets. It scans images with a local vision-language model, stores prompt metadata next to each image, browses those assets visually, and combines selected prompt parts into a generation prompt.

The internal scanner supports **Qwen2.5-VL** pairs and separately installed Qwen3-VL and Qwen3.5 vision models described below. Qwen3 model support is experimental; results vary by model.

## License

GPM is licensed under the [Apache License 2.0](LICENSE). You may use, modify, distribute, and use it commercially. Forks and redistributed versions must preserve the copyright, license, and attribution notices in [NOTICE](NOTICE), which credits Robert Scott as the original creator.

## Features

- Recursively scan supported images and write sibling JSON metadata.
- Keep person/subject and scene/environment prompt parts separate.
- Browse image folders inside ComfyUI and load metadata from selected images.
- Select assets manually, sequentially, or through a non-repeating random cycle.
- Combine prompt halves with optional LoRA tags.
- Edit built-in prompt presets, create user presets, and maintain ban lists.
- Isolate local GGUF scans in a worker process so VRAM is released when scanning ends.
- Compile validated MOSS-Image pixel-layout JSON into a model-facing prompt with `GPM MOSS Layout Compiler`.

The `GPM MOSS Folder Scanner` analyzes images using a supported Qwen3-VL or Qwen3.5 model and stores editable layouts in their JSON sidecars, preserving other prompt fields. `SKIP_EXISTING` leaves saved MOSS layouts intact; `OVERWRITE_MOSS` replaces only the MOSS layout. The separate `GPM MOSS Gallery Browser` loads those layouts when you select an image and lets you draw, edit, reorder, and save boxes. Connect its `moss_prompt`, `width`, and `height` outputs to the corresponding MOSS image-generation inputs. Drafts use the [MOSS pixel-layout format](https://github.com/OpenMOSS/MOSS-Image/blob/main/skills/moss-image-prompt-enhancer/references/layout.md). Verify detected boxes and labels before using them.

To customize the MOSS scanner instructions, load the built-in `MOSS` preset in `GPM VLM Prompt Saver`, edit it, and save it as a new user preset. Select that preset in the `prompt_preset` dropdown on the MOSS Folder Scanner or MOSS Image Analyzer; the preset list updates after saving. Keep the MOSS JSON fields, depth categories, and 0–1000 bounding-box instructions in your custom prompt so the scanner can validate and compile the result. Built-in prompts cannot be overwritten.

The MOSS Folder Scanner's `max_image_size` controls the longest side of the JPEG sent to the vision model: 768px, 1024px (default), 1536px, 2048px, or Original. Smaller images are not enlarged, and Original applies no GPM downscaling. The ComfyUI log records the dimensions sent for each image. This setting does not change the MOSS generation canvas. Higher values can increase memory use, processing time, and vision-token usage; the existing model context and output limits stay unchanged, so large inputs may fail. The model backend may also apply its own processing.

For an image without an existing layout, the MOSS editor chooses a nearby standard aspect ratio and an approximately one-megapixel canvas with dimensions divisible by 16. Existing saved layouts keep their dimensions. The grid checkbox controls an overlay, the image visibility and opacity controls adjust the reference image, and the Object and Text buttons change the selected box type. Existing character labels remain compatible and are displayed as Object.

The MOSS Gallery Browser fits its height to its controls. It adjusts when controls wrap or the layout changes, and can be resized down to the space the controls need.

New MOSS scans ask the model to classify each item as background, midground, or foreground and sort the items in that order. Depth is estimated from the image and can be wrong; use the gallery arrows to correct it. Existing saved layouts are not reordered automatically.

## Included workflows

The `workflows/` directory contains importable ComfyUI examples. Click an image to open its workflow file.

| Workflow | Purpose |
| --- | --- |
| [Scanner](workflows/GPM_Scanner_workflow.json) | Configure the internal scanner and inspect its summary. |
| [Browser and generation](workflows/GPM_browser_workflow.json) | Pick two prompt assets, combine them, and use the result in a generation graph. |
| [Prompt editor / saver](workflows/GPM_Editor_Saver_workflow.json) | Load a preset into editable fields and save a user preset. |
| [MOSS folder scanner](workflows/GPM-Moss-Scanner.json) | Scan a folder and save editable MOSS layouts. |
| [MOSS gallery and generation](workflows/GPM-Moss-gallery-browser-BBOX.json) | Browse, edit, and use MOSS layouts. |

### Scan a folder

[![Scanner workflow](images/GPM_scanner_workflow.png)](workflows/GPM_Scanner_workflow.json)

### Browse assets and generate

[![Browser workflow](images/GPM_browser_workflow.png)](workflows/GPM_browser_workflow.json)

### Edit and save a prompt preset

[![Prompt editor and saver workflow](images/GPM_editor_saver_workflow.png)](workflows/GPM_Editor_Saver_workflow.json)

### Scan MOSS layouts

[![MOSS scanner workflow](images/GPM-Moss-Scanner.png)](workflows/GPM-Moss-Scanner.json)

### Browse and edit MOSS layouts

[![MOSS gallery workflow](images/GPM-Moss-gallery-browser-BBOX.png)](workflows/GPM-Moss-gallery-browser-BBOX.json)

Both screenshots also contain their matching importable workflows. Set your own image folder and select locally installed model files. The scanner example uses the built-in MOSS preset; screenshots show the creator’s settings. These examples include Show Text nodes from ComfyUI-Custom-Scripts; generation also requires the corresponding MOSS nodes and models.

## Install

### ComfyUI Manager

Gallery Prompt Manager is packaged for the Comfy Registry as `gallery-prompt-manager`. Install it from ComfyUI Manager and restart ComfyUI.

The Registry installs the normal Python requirements. The optional internal VLM scanner additionally needs a compatible `llama-cpp-python` runtime; follow the [manual setup guide](docs/setup.md) to install the validated runtime for your hardware.

### Manual install

1. Clone or copy this repository to `ComfyUI/custom_nodes/GPM`.
2. Open a terminal in the GPM folder using the same Python environment ComfyUI uses.
3. Install normal dependencies:

   ```powershell
   python -m pip install -r .\requirements.txt
   ```

4. Run the GPM installer for its special `llama-cpp-python` handling:

   ```powershell
   python .\install.py
   ```

5. Restart ComfyUI.

The installer leaves a working `llama-cpp-python` install alone. See [docs/setup.md](docs/setup.md) for CUDA wheel, CPU fallback, and advanced install details.

## Validated scanner model

### Experimental Qwen3-VL 4B and 8B on Windows

An isolated llama.cpp server can run dense Qwen3-VL vision GGUF models, including the tested [Huihui 4B](https://huggingface.co/noctrex/Huihui-Qwen3-VL-4B-Instruct-abliterated-GGUF) and [8B](https://huggingface.co/noctrex/Huihui-Qwen3-VL-8B-Instruct-abliterated-GGUF) pairs. GPM identifies supported architectures from GGUF metadata; other publishers and quantizations can be selected. Keep each model and its matching projector together in a separate folder. Automatic pairing only selects a local, unambiguous projector. GPM checks projector type and dimensions where available, but these checks cannot prove that different files were trained as a pair.

On Windows x64, the GPM installer attempts to set up the separate [llama.cpp b12843](https://github.com/ggml-org/llama.cpp/releases/tag/b12843) runtime automatically for detected RTX 3060/Ampere (compute 8.6) or RTX 5070/Blackwell (compute 12.0) systems with NVIDIA driver 580 or newer. It announces an approximately 630 MB download, verifies official SHA-256 checksums, and keeps an existing working runtime. The RTX 5070 configuration was tested by the maintainer; automated CUDA 13 installation and a Qwen3.5 4B MOSS scan were tested on an RTX 3060. Other GPUs and CPU-only systems are not set up automatically. See [setup instructions](docs/setup.md) for repair and manual alternatives.

For manual installation, install a compatible Windows CUDA llama.cpp release separately; the tested version is [llama.cpp b12843](https://github.com/ggml-org/llama.cpp/releases/tag/b12843). Place its server runtime files in `qwen3_runtime/runtime/` and matching CUDA DLLs in `qwen3_runtime/cuda/` under the GPM node folder. Alternatively set `GPM_QWEN3_SERVER` to the server executable and `GPM_QWEN3_CUDA_DIR` to the CUDA DLL folder before launching ComfyUI. Restart ComfyUI, select the desired model and `(auto)` projector in the internal scanner, then test a small folder first. The 8B model requires more memory. This separate backend does not replace the Qwen2.5 runtime. Image quality and larger scans still need broader testing.

### Experimental Qwen3.5 4B and 9B on Windows

The same isolated runtime can use dense Qwen3.5 vision GGUF models, including the tested Huihui 4B and 9B pairs. Each model needs its matching vision projector. Other Qwen3.5 models and quantizations are experimental: model size, runtime support, output quality, and MOSS bounding-box accuracy can vary. Try a small test folder before a larger scan.

### Qwen2.5-VL

GPM’s internal scanner is currently validated with the Qwen2.5-VL captioning GGUF family. The included scanner workflow uses this family:

- [Qwen2.5-VL Abliterated Caption GGUF](https://huggingface.co/prithivMLmods/Qwen2.5-VL-Abliterated-Caption-GGUF)

Use a matching model and `mmproj` from the same release. Place both under one of these directories, then refresh ComfyUI:

- `ComfyUI/models/llm/`
- `ComfyUI/models/llm/GGUF/`
- `ComfyUI/models/GGUF/`

Fresh scanner nodes prioritize detected Qwen2.5-VL files in the model dropdown. Qwen3-VL and Qwen3.5 entries use the separate experimental Windows runtime described above.

## Quick start

1. Import [GPM_Scanner_workflow.json](workflows/GPM_Scanner_workflow.json).
2. Choose the Qwen2.5-VL model and matching `mmproj`.
3. Set `root_folder` to your image folder.
4. Leave `overwrite_mode` on `SKIP_EXISTING` for a non-destructive first run.
5. Queue the workflow. GPM writes a JSON sidecar beside each successful image.
6. Import [GPM_browser_workflow.json](workflows/GPM_browser_workflow.json), point the Gallery Browser nodes at your scanned folders, and select images.

The scanner keeps the model loaded for a normal scan. A parent-side watchdog observes sidecar progress instead of asking you to guess a full-folder timeout. If an image stalls after scanning has started, it is deferred for that run and remains eligible for a later `SKIP_EXISTING` rescan.

## Nodes

| Node | Use |
| --- | --- |
| `GPM VLM Scanner (Internal)` | Scan one selected prompt preset with the validated local GGUF runtime. |
| `GPM VLM Scanner (Internal Advanced)` | Scan one or more prompt families with advanced runtime controls. |
| `GPM Gallery Browser` | Browse image folders and load prompt sidecars. |
| `GPM MOSS Folder Scanner` | Scan image folders and save MOSS layouts in sidecars. |
| `GPM MOSS Image Analyzer` | Analyze one image and output a MOSS layout. |
| `GPM MOSS Gallery Browser` | Browse images and edit, reorder, and save MOSS layouts. |
| `GPM MOSS Layout Compiler` | Compile an editable pixel layout for MOSS generation. |
| `GPM Prompt Combiner` | Join person, scene, and optional LoRA tags into a clean prompt. |
| `GPM VLM Prompt Saver` | Load, edit, create, update, or delete user prompt presets. |
| `GPM VLM Prompt Loader` | Emit a preset bundle for connected Saver workflows. |
| `GPM VLM Internal Diagnostics` | Report local `llama_cpp`, model discovery, and multimodal-handler readiness. |

## Metadata format

GPM writes prompt data in a JSON file beside the scanned image, preserving unrelated keys already present.

```json
{
  "sdxl_person": "subject description",
  "sdxl_scene": "environment description",
  "pony_person": "subject description",
  "pony_scene": "environment description",
  "natural_person": "subject description",
  "natural_scene": "environment description"
}
```

`SKIP_EXISTING` skips an image only when the selected prompt family already has data. `OVERWRITE_FAMILY` replaces only the selected family’s two fields.

## Prompt presets

Built-in presets are available for `SDXL`, `Pony`, `Natural Language`, and `MOSS`. They are read-only templates. User presets are stored separately at:

```text
ComfyUI/user/default/GPM/vlm_prompt_presets.json
```

Use **Load selected preset into fields** on `GPM VLM Prompt Saver`, edit the visible fields, then select a save action and queue the node. Dropdowns display readable preset names; older workflows that saved raw preset IDs remain compatible.

## Troubleshooting and support

- Start with `GPM VLM Internal Diagnostics` when model or `llama_cpp` setup does not behave as expected.
- Confirm the model and `mmproj` come from the same Qwen2.5-VL release.
- Use `debug_mode=ON` when investigating unexpected captions; it writes runtime trace data to sidecar metadata.
- Include your ComfyUI version, GPM commit/version, selected model/mmproj names, and relevant scanner summary when opening a bug report.

## Development

Run project checks from the repository root:

```powershell
.\scripts\verify.ps1
pytest
```

Additional documentation:

- [Setup guide](docs/setup.md)
- [Architecture](docs/architecture.md)
- [Changelog](CHANGELOG.md)

## Before publishing a release

The code, workflows, screenshots, documentation, and verification instructions are prepared for a public release. See [docs/public-release-checklist.md](docs/public-release-checklist.md) when preparing a release.

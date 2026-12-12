# CHANGELOG

All notable user-visible changes should be recorded here.

## 1.1.1 - 2026-12-11

### Added
- Added isolated Qwen3/Qwen3.5 runtime setup and repair for supported Windows NVIDIA systems using checksum-verified official llama.cpp packages.

### Fixed
- Improved missing-runtime and server-startup guidance for Qwen3 models.

## 1.1.0 - 2026-12-02

### Added
- Added MOSS folder and single-image scanners, an editable gallery with bounding boxes, and a MOSS layout compiler.
- Added MOSS scanner and gallery example workflows and screenshots with embedded workflows.
- Added separately installed Windows llama.cpp support for dense Qwen3-VL and Qwen3.5 GGUF vision models with matching projectors.
- Added the editable MOSS prompt preset and maximum scanner input image size selector.

### Changed
- MOSS layouts preserve existing sidecar fields and order new detections from background to foreground where possible. Users can edit boxes, text, ordering, image visibility, and opacity.
- The MOSS gallery outputs the compiled prompt and canvas dimensions for image generation.
- Preset choices refresh after user presets are saved or deleted.

### Fixed
- Improved scanner progress accounting across worker restarts and Windows worker shutdown handling.
- Improved gallery scrolling, editor sizing, per-image draft reset, and save confirmation feedback.

## 1.0.2 - 2026-09-30

### Fixed
- Debounced Gallery Browser DOM width updates during Nodes 2 drag-resizing to prevent visual flashing while still applying the final width after the drag settles.

## 1.0.1 - 2026-09-30

### Fixed
- Restored Gallery Browser initialization on current ComfyUI frontend builds where workflow nodes can be created before the legacy node-definition hook runs.
- Kept the embedded Gallery Browser panel width synchronized when ComfyUI restores or changes a workflow node's saved size.

### Changed
- Added an idempotent node-created fallback for the Gallery Browser frontend while retaining the legacy hook for older ComfyUI builds.

### Documentation
- Added public-facing workflow examples and screenshots for scanning, gallery-browser generation, and prompt preset editing/saving.
- Reworked the README into a public-release guide with installation, validated-model, workflow, metadata, and support information.

### Changed
- Removed the retired external/API `GPM VLM Scanner` from the registered ComfyUI node set; the supported scanner nodes are now the internal GGUF variants.
- Removed the user-facing `timeout_seconds` scanner widget. Internal scanning now uses a parent-side sidecar-progress watchdog: after output begins, a prolonged gap (minimum 12 seconds and adaptive to observed pace) is treated as a stalled image.

### Added
- Built-in SDXL, Pony, and Natural Language scanner presets now request visibility-based natural skin texture and plain, anatomically accurate descriptions for clearly adult subjects.
- `GPM VLM Prompt Saver` node-local preset-loading proof of concept:
  - a `load_preset` selector and **Load selected preset into fields** button
  - a small read-only GPM endpoint that resolves the preset and records the same source state as `LOAD FROM SOURCE`
  - immediate population of the editable Saver fields without queueing the workflow
- First private prototype implementation of `GPM Gallery Browser` node.
- Folder navigation helpers that keep traversal inside a chosen root folder.
- Image filtering for `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`.
- Sibling JSON prompt loading for `sdxl_person` and `sdxl_scene`.
- Graceful fallback behavior when sidecar JSON is missing or invalid.
- Initial tests for browser core listing, navigation, and JSON loading behavior.
- First private prototype implementation of `GPM Prompt Combiner` node.
- Prompt combiner core helper/tests for ordered merge of person + scene + optional LoRA tags with separator cleanup.
- Prompt-profile-ready gallery UI controls: `SDXL`, `Pony`, `Natural Language`.
- Gallery selection controls: persistent `Manual`, `Sequential`, and non-repeating-cycle `Random`; automated selections show a green active-image highlight.
- One-time migration script `scripts/migrate_prompt_keys.py` for JSON key rename.
- Manual `Save to JSON` action in gallery browser UI to persist active-profile prompt edits for the currently selected image.
- First implementation of `GPM VLM Scanner` node with recursive root-folder image discovery and GGUF-only backend mode.
- New preset manager helper module `gpm_vlm_presets.py` with global `gpm_vlm_presets.json` storage and built-in read-only presets (`SDXL`, `Pony`, `Natural Language`).
- New backend-only VLM prompt preset manager module `gpm_vlm_prompt_presets.py` for upcoming editor/dropdown integration:
  - read-only built-ins (`builtin-sdxl`, `builtin-pony`, `builtin-natural-language`)
  - user-editable presets saved to ComfyUI user data when available (`ComfyUI/user/default/GPM/vlm_prompt_presets.json`)
  - safe malformed-JSON fallback with status warning, plus atomic user preset writes
  - helper APIs for load/get/save/clone/delete/validate workflows
- New `GPM VLM Prompt Editor` utility node:
  - main UI actions are now `Preview Selected`, `Clone Selected As User Preset`, `Save User Preset`, and `Delete User Preset`
  - legacy action aliases remain compatible (`Load` -> `Preview Selected`, `Clone Selected` -> `Clone Selected As User Preset`)
  - no longer exposes `family` or custom preset-id inputs in normal required UI fields
  - resolves family directly from `selected_preset` to prevent mismatched family edits
  - save from built-ins now auto-creates `user-*` presets without requiring user-typed IDs
  - returns split preview/edit outputs (`preset_name_out`, `family_out`, `system_prompt_out`, `use_ban_list_out`, `ban_list_out`) for copy/paste workflows
  - preview status now explicitly explains ComfyUI widget limitation (node outputs cannot auto-fill this node's own inputs)
  - uses stable preset ids from backend preset manager
  - enforces built-in protection (built-ins are loadable/cloneable but not overwritable/deletable)
  - parses multiline ban-list text into normalized `list[str]` when saving user presets
  - returns friendly status + pretty JSON payloads instead of raising on normal user mistakes
- New `GPM VLM Prompt Loader` utility node:
  - loads selected preset id and returns a normalized `preset_bundle` (`GPM_VLM_PROMPT_PRESET`) plus status/json
  - read-only behavior (no save/delete/mutation)
  - friendly missing-preset status output
- New `GPM VLM Prompt Saver` utility node:
  - explicit actions: `LOAD FROM SOURCE`, `SAVE AS NEW USER PRESET`, `UPDATE EXISTING USER PRESET`, `DELETE USER PRESET`
  - built-ins can be used as templates for save-as-new, but are blocked from update/delete
  - source is connected as one custom bundle input from Loader (`source_preset`)
  - node-local source metadata is persisted by node unique id after `LOAD FROM SOURCE`
  - save/update/delete actions intentionally ignore live source input to prevent overwriting edited Saver fields
  - multiline ban-list text is normalized to `list[str]` while preserving terms even when `use_ban_list=OFF`
- Scanner preset dropdowns now show readable preset names instead of internal `user-…` IDs while continuing to resolve the stable IDs internally.
- Internal scanner worker timeout is now batch-aware: unlimited scans receive a 30-minute minimum and finite scan limits scale the worker allowance with the requested image count.
- Internal scanner keeps its VLM loaded for a full requested scan. After a hard worker timeout, it defers the stalled image for that run and continues with the remaining eligible images; the deferred image remains available to `SKIP_EXISTING` rescans.
- New scanner backend helper module `gpm_vlm_backend.py` for family-slot mapping, skip/overwrite logic, robust scan summaries, and sidecar JSON updates that preserve unrelated fields.
- Runtime abstraction groundwork for scanner backends with shared orchestration:
  - `gpm_vlm_runtime_base.py`
  - `gpm_vlm_runtime_api.py` (current OpenAI-compatible endpoint behavior)
  - `gpm_vlm_runtime_internal.py` (in-process GGUF runtime path)
- Lightweight recommended-model metadata for built-in VLM presets using `mradermacher/Gliese-Qwen3.5-9B-Abliterated-Caption-GGUF`.
- New `GPM VLM Scanner (Internal Advanced)` node for in-process GGUF scanning with optional runtime tuning controls.
- New `gpm_vlm_model_discovery.py` helper for ComfyUI model-folder GGUF/mmproj discovery and mmproj auto-pairing.
- New `GPM VLM Internal Diagnostics` node for fast environment checks (Python/platform, `llama_cpp` import/version, multimodal handler visibility, family support detection, and model/mmproj path resolution without loading models).
- New `GPM VLM Free VRAM` node for explicit ComfyUI-style post-scan cleanup:
  - clears GPM internal cached VLM runtime references
  - always runs best-effort `gc.collect()` and `torch.cuda.empty_cache()` when available
  - optional aggressive ComfyUI cleanup (`unload_all_models`, `soft_empty_cache`)
- Optional `debug_mode` input on internal scanner nodes that adds concise startup compatibility payload fields on internal startup failure (family/handler selection path, constructor kwargs summary, resolved paths, file sizes, llama-cpp version).
- Internal diagnostics now expose backend probe details (`backend_probe`, probe method/error, import/version), runtime request parameters (`n_gpu_layers`, `n_ctx`, `n_batch`, `threads`), selected handler/family, resolved paths, and constructor kwarg filtering results in JSON.
- New `install.py` staged installer for dependency reliability:
  - normal requirements install from `requirements.txt`
  - explicit special-case `llama-cpp-python` handling when `llama_cpp` import is missing
  - post-install dependency/status report with readiness summary (`READY`/`PARTIAL`/`NOT READY`)
- Llama install policy modes in installer: `auto` (default), `cpu`, `cuda` (via `GPM_LLAMA_INSTALL_MODE`) with mode-aware verification/reporting fields.
- New import-time GPM startup dependency diagnostics block (visibility-only; no auto-pip) covering Pillow/llama_cpp/internal-support status and internal readiness.

### Changed
- Internal scanner preset plumbing now uses backend preset manager data (`gpm_vlm_prompt_presets.py`) through a compatibility adapter:
  - `GPM VLM Scanner (Internal)` now uses `prompt_preset` (default `builtin-sdxl`) and resolves built-in/user preset ids safely.
  - `GPM VLM Scanner (Internal Advanced)` now supports per-family preset selection (`sdxl_preset`, `pony_preset`, `natural_preset`) with family toggles (`scan_sdxl`, `scan_pony`, `scan_natural`).
  - invalid/missing preset ids and malformed user preset JSON now fall back to family-appropriate built-ins without crashing scans.
  - internal scanner/worker preset payload flow now passes resolved preset objects directly into subprocess requests for consistent behavior.
  - when a preset enables ban-list use, a short ban-list instruction is appended to the effective system prompt at runtime (without changing sidecar JSON schema).
- Prompt preset UX has been split from one all-in-one editor into a two-node workflow:
  - `GPM VLM Prompt Loader` for loading/outputting fields
  - `GPM VLM Prompt Saver` for explicit save/update/delete actions
  - legacy all-in-one editor node is no longer registered in ComfyUI node mappings
- Internal scanner execution now defaults to subprocess isolation for reliable VRAM release:
  - `GPM VLM Scanner (Internal)` now always runs scans in a subprocess worker and no longer relies on in-process lifecycle cleanup for VRAM release.
  - `GPM VLM Scanner (Internal Advanced)` now also always runs scans in subprocess isolation.
  - Advanced internal lifecycle controls (`execution_mode`, `unload_on_complete`) were removed from UI to prevent undesirable VRAM-retention paths.
  - Internal scan summaries now include `internal_execution_mode`, `worker_return_code`, and `worker_elapsed_seconds` (with worker stdout/stderr tails on subprocess failure paths).
- Internal scanner lifecycle UX now uses fixed subprocess isolation:
  - `GPM VLM Scanner (Internal)` and `GPM VLM Scanner (Internal Advanced)` run with fixed subprocess defaults.
  - `keep_model_loaded` remains ON internally during each scan run for stability/performance.
  - At scan completion, when `unload_on_complete=ON`, backend now force-releases the active internal runtime instance and clears cached runtime state via `GPMGGUFInternalRuntime.release_instance_and_cache(...)`, even when `keep_model_loaded=ON`.
  - Internal scanner `summary_json` now includes explicit lifecycle request fields:
    - `internal_keep_model_loaded_requested`
    - `internal_unload_on_complete_requested`
    - `node_runtime_lifecycle_mode`
- Internal scanner UX defaults were refined:
  - `keep_model_loaded` was removed from scanner node UIs and is now always ON internally.
  - `GPM VLM Scanner (Internal)` no longer exposes `unload_on_complete`; it now always unloads on completion.
  - `GPM VLM Scanner (Internal Advanced)` no longer exposes lifecycle toggles (`execution_mode`, `unload_on_complete`); it is now runtime-tuning only.
- `GPM VLM Free VRAM` node is no longer registered in node mappings; scanner nodes are now the primary VRAM lifecycle control path.
- Internal scanner defaults now favor repeated-scan stability:
  - `GPM VLM Scanner (Internal)` now defaults to `keep_model_loaded=ON`.
  - `GPM VLM Scanner (Internal Advanced)` now defaults to `keep_model_loaded=ON` (UI label includes VRAM/stability tradeoff guidance).
- Internal runtime now exposes a public cache-clear helper (`GPMGGUFInternalRuntime.clear_cached_runtime(...)`) for explicit workflow-controlled cleanup nodes.
- Internal VLM runtime lifecycle and memory behavior are now explicitly managed for repeated scans:
  - Added concise runtime lifecycle logs for create/reuse/release paths.
  - Non-cached runs now proactively clear stale class-level cached runtimes before startup to avoid accidental retention from prior keep-loaded sessions.
  - Runtime release now uses explicit close/shutdown best-effort cleanup plus GC/cache cleanup, instead of relying on object finalizers.
- Internal scan image preprocessing now caps inference input to a 1024px long-edge (aspect-ratio preserved) to reduce VRAM/shared-memory pressure on large source images.
- Reduced temporary gallery restore debug logging; kept only concise warning/fallback logs for persistence issues.
- Project status moved from planning-only to active prototype implementation.
- README/setup/architecture/task docs updated for the implemented browser-node scope.
- Hard schema switch for scanner/browser metadata from `person_prompt`/`scene_prompt` to `sdxl_person`/`sdxl_scene` (no legacy fallback reads).
- Package node registration now includes `GPM VLM Scanner` while preserving existing browser and combiner node registration.
- Internal runtime path now runs in-process (`llama-cpp-python` vision flow) instead of launching a local HTTP server process.
- `GPM VLM Scanner (Internal)` node inputs now use model/mmproj dropdowns and remove executable/path/host/port arguments.
- Shared scan backend now records internal runtime metadata (`runtime_mode`, `model_name`, `mmproj_name`, resolved model paths, keep-loaded setting) for internal scans.
- Internal GGUF runtime now uses a dedicated Qwen-VL loading path modeled after maintained ComfyUI Qwen-VL nodes:
  - Qwen-specific chat handler kwargs (`clip_model_path` + optional image-token controls) with constructor-signature filtering
  - Qwen-specific Llama constructor profile (`swa_full`, `top_k`, `pool_size`, image token bounds) with constructor-signature filtering
  - LLava-family models keep the existing generic internal path
- Internal startup diagnostics now record requested vs filtered Llama constructor kwargs and dropped kwargs, making environment/build incompatibilities easier to diagnose.
- Internal runtime startup metadata now includes best-effort backend capability detection (CUDA/Vulkan/Metal/HIP/SYCL/OpenCL when detectable), plain-English backend status, GPU offload request flags, and debug-mode hinting when GPU offload is requested but probes look CPU-only.
- Dependency policy clarified:
  - `requirements.txt` remains minimal and excludes `llama-cpp-python`
  - special `llama-cpp-python` installation is centralized in `install.py`
  - install reporting now explicitly surfaces mode, special-install attempt/result, llama-cpp version, and mode-aware readiness (`READY`/`PARTIAL`/`NOT READY`)
- Installer flow now matches standard ComfyUI llama/VLM custom-node expectations:
  - no in-UI installer node
  - no startup auto-install behavior
  - `install.py` handles special `llama-cpp-python` installation only when `llama_cpp` is missing
  - CUDA path tries the cuBLAS wheel index strategy, then falls back to standard `pip install --upgrade llama-cpp-python`
- Startup diagnostics remain lightweight and non-invasive, but no longer depend on install-state markers.
- Install/docs positioning is now explicit:
  - ComfyUI Manager is the supported install path
  - manual clone/copy is an advanced fallback
  - `install.py` is retained for special `llama-cpp-python` wheel handling only
- `install.py` CUDA strategy is now safer for normal users:
  - local CUDA source build is no longer attempted by default in `auto`/`cuda`
  - new `GPM_LLAMA_INSTALL_MODE=cuda-build` enables explicit advanced local CUDA source build attempts
  - unsupported CUDA tags (for example `cu130`) now log an explicit opt-in message and continue with CPU fallback
  - CUDA source-build attempts now use a 90-minute timeout before CPU fallback
  - `llama-cpp-python` package target is centralized under installer constant `LLAMA_PIP_SPEC`
- Per-image scan sidecar metadata is now intentionally minimal and stable by default:
  - `gpm_meta.vlm_scan` now stores only `family`, `preset_id`, `backend`, `runtime`, `model`, `status`, and `scanned_at`.
  - verbose internal runtime/debug details were moved out of normal `vlm_scan` and now write to `gpm_meta.vlm_scan_debug` only when internal scanner `debug_mode=ON`.
- Internal runtime multimodal request construction is now family-aware:
  - `qwen_vl` sends object-style `image_url` payloads
  - `llava` sends string-style `image_url` payloads
- Internal runtime now explicitly resets per-image request state each scan call and exposes consumable per-image debug traces for scan orchestration.
- Internal runtime now separates "model may load" from "family approved for reliable scan correctness" with a centralized family support gate.
- Internal scanner startup debug metadata now includes support-gating fields: `detected_model_family`, `selected_chat_handler`, `family_support_status`, `support_reason`.

### Fixed
- Randomizer `ON` now reselects one visible image per execution cycle in queued runs (backend-driven); `OFF` preserves manual selection and prompt edits during runs.
- Added `IS_CHANGED` handling for `GPM Gallery Browser` so `ON` forces rerun each queued cycle (prevents ComfyUI cache reuse), while `OFF` remains cache-friendly.
- Save endpoint now preserves unrelated keys in existing sibling JSON files and only updates active-profile prompt keys.
- Scoped `Save to JSON` to the clicked browser-node instance by sending/validating `node_id`; save requests now include per-node debug context and no-op safely when no image is selected.
- Browser prompt text areas are now editable, and execution uses the current editor text instead of reloading sibling JSON on each run.
- Persisted `selected_image_rel` alongside root/current browser state and restore it safely only when the image still exists under the restored folder context.
- Strengthened selected tile styling with a bold red border and subtle glow/background change for clearer visual selection state.
- Removed the leftover cut-off line above top controls by fully hiding internal persistence widgets.
- Fixed gallery vertical resize behavior so extra node height expands the middle grid area instead of leaving dead space below prompt panels.
- Fixed repeated-click shift bug by skipping selection rerender/prompt reload when clicking the already-selected image.
- Fixed gallery persistence collisions by storing browser state per ComfyUI node id instead of one shared global state.
- Fixed gallery restore on reload by waiting for a valid ComfyUI node id before requesting persisted state and by enforcing strict node-id-keyed backend state loading.
- Fixed restore order so reload uses existing hidden widget state first and only falls back to per-node JSON state when widget restore state is empty.
- Fixed a high-severity internal scan correctness risk where mismatched multimodal image payload format could lead to generic/off-image outputs.
- Added debug-only per-image trace writes to sidecars under `gpm_meta.vlm_scan_debug_trace` (image path/hash, output path, prompt sent, raw response, parsed prompts).
- Added lightweight debug guard: when debug mode is ON and a response looks like generic family/living-room text for a likely different image type, scanner warns and skips overwriting existing sidecar JSON for that image.
- Internal scanner now blocks unvalidated internal multimodal families (including Gliese/Qwen3.x variants) from running scan writes; only Qwen2.5-VL is currently approved for internal scan correctness.
- Startup dependency diagnostics now probe GPM internal support imports package-locally first (with absolute fallback), fixing false `MISSING` reports for `gpm_vlm_internal_multimodal` in package-based ComfyUI installs.
- Startup dependency diagnostics now print one concise internal-support detail line on import failure (without traceback spam).
- Managed global user preset ids (`sdxl_user`, `pony_user`, `natural_user`) that auto-initialize from matching built-ins when missing.
- Preset generation setting coverage for `temperature`, `top_p`, and `max_tokens` with validation/clamping.
- Internal `unload_on_complete` cleanup now explicitly releases multimodal chat-handler/mmproj runtime references in addition to llama runtime/cache references, with expanded runtime cleanup metadata for active/cached llm+handler release attempts.

### Removed
- `GPM Install Dependencies` node and its registration from node mappings.
- Install-state marker flow (`.gpm_install_state.json`) and marker-specific startup messaging.











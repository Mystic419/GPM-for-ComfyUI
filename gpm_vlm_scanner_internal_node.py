from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .gpm_vlm_backend import (
    BACKEND_GGUF,
    OVERWRITE_FAMILY,
    OVERWRITE_SKIP_EXISTING,
    scan_images_with_preset,
)
from .gpm_vlm_model_discovery import (
    AUTO_MMPROJ_OPTION,
    discover_gguf_model_choices,
    discover_mmproj_choices,
    resolve_model_and_mmproj_paths,
)
from .gpm_vlm_runtime_base import RUNTIME_MODE_INTERNAL
from .gpm_vlm_scanner_node import (
    WRITE_SCAN_REPORT_MODES,
    WRITE_SCAN_REPORT_OFF,
    WRITE_SCAN_REPORT_ON,
    _build_status_text,
    _write_scan_report,
)
from .gpm_vlm_presets import get_preset_generation_settings
from .gpm_vlm_prompt_presets import get_all_presets
from .gpm_vlm_prompt_preset_adapter import (
    get_default_preset_id_for_family,
    get_vlm_prompt_preset,
    list_vlm_prompt_preset_options,
)

EXECUTION_MODE_SUBPROCESS = "SUBPROCESS (Recommended: releases VRAM after scan)"
# One worker keeps the VLM loaded for the full scan.  A parent-side watchdog
# detects loss of scan progress instead of imposing a guessed whole-folder ETA.
INTERNAL_RUNTIME_REQUEST_TIMEOUT_SECONDS = 180
WATCHDOG_STARTUP_GRACE_SECONDS = 180
WATCHDOG_MIN_IDLE_SECONDS = 12
WATCHDOG_MAX_IDLE_SECONDS = 90
WATCHDOG_POLL_SECONDS = 1.0
INTERNAL_WORKER_IMAGE_BATCH_SIZE = 0


_INTERNAL_STARTUP_ERROR_PREFIXES = (
    "internal runtime requires llama-cpp-python",
    "internal model file was not found",
    "internal mmproj file was not found",
    "selected GGUF appears to be a text-only model",
    "selected GGUF does not look like a supported internal vision model",
    "model/mmproj may be mismatched",
    "internal_model_name is required for internal mode",
    "mmproj_name is required for internal mode",
    "internal model family could not be inferred safely",
    "internal runtime family inference failed",
    "internal runtime chat handler resolution failed",
    "internal scan correctness is currently verified for Qwen2.5-VL only",
    "unsupported internal multimodal model family",
    "installed llama-cpp-python build does not support internal family",
    "internal runtime failed to load model",
    "internal runtime model is not loaded",
    "internal runtime inference failed",
    "mmproj auto-pair failed",
    "no mmproj GGUF files were found",
    "no GGUF VLM model was selected",
    "selected GGUF model was not found",
    "selected mmproj model was not found",
)


def _build_internal_status_text(summary: dict[str, Any]) -> str:
    error_text = str(summary.get("error", "")).strip()
    if error_text and error_text.startswith(_INTERNAL_STARTUP_ERROR_PREFIXES):
        return f"Startup failed: {error_text}"
    status = _build_status_text(summary)
    deferred = int(summary.get("deferred_timeout_candidates", 0) or 0)
    if deferred and not error_text:
        status += f" | Deferred {deferred} (included in skipped; retry later)"
    return status


def _model_choices() -> list[str]:
    return discover_gguf_model_choices()


def _mmproj_choices() -> list[str]:
    return discover_mmproj_choices()


def _empty_scan_error(preset_id: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "error": message,
        "preset_id": preset_id,
        "total_found": 0,
        "processed": 0,
        "skipped": 0,
        "failed": 0,
        "failures": [],
    }


def _preset_choice_pairs_for_family(family: str | None = None) -> list[tuple[str, str]]:
    options = list_vlm_prompt_preset_options(family)
    # Older installations of the adapter returned only {"id": ...}.  Read
    # names from the source-of-truth preset store as a compatibility fallback,
    # so this scanner file alone gives user presets readable labels.
    names_by_id = {
        str(preset.get("id", "")).strip(): str(preset.get("name", "")).strip()
        for preset in get_all_presets()
        if isinstance(preset, dict) and str(preset.get("id", "")).strip()
    }
    pairs: list[tuple[str, str]] = []
    for item in options:
        if not isinstance(item, dict):
            continue
        preset_id = str(item.get("id", "")).strip()
        label = str(item.get("name", "")).strip() or names_by_id.get(preset_id, "") or preset_id
        if preset_id:
            pairs.append((preset_id, label))
    if not pairs:
        fallback_id = get_default_preset_id_for_family(family or "sdxl")
        return [(fallback_id, fallback_id)]

    name_counts: dict[str, int] = {}
    for _, label in pairs:
        name_counts[label.casefold()] = name_counts.get(label.casefold(), 0) + 1

    used_labels: set[str] = set()
    resolved_pairs: list[tuple[str, str]] = []
    for preset_id, label in pairs:
        if name_counts[label.casefold()] > 1:
            kind = "User" if preset_id.startswith("user-") else "Built-in"
            label = f"{label} ({kind})"
        if label in used_labels:
            label = f"{label} [{preset_id}]"
        used_labels.add(label)
        resolved_pairs.append((preset_id, label))
    return resolved_pairs


def _preset_choices_for_family(family: str | None = None) -> list[str]:
    return [label for _, label in _preset_choice_pairs_for_family(family)]


def _preset_choice_default(family: str | None = None) -> str:
    default_id = get_default_preset_id_for_family(family or "sdxl")
    for preset_id, label in _preset_choice_pairs_for_family(family):
        if preset_id == default_id:
            return label
    return _preset_choices_for_family(family)[0]


def _preset_id_from_choice(value: Any, family: str | None = None) -> str:
    requested = str(value or "").strip()
    for preset_id, label in _preset_choice_pairs_for_family(family):
        if requested == preset_id or requested == label:
            return preset_id
    # The basic scanner has one picker containing every family, but legacy
    # callers still provide SDXL as its fallback family.  If the displayed
    # name belongs to another family, resolve it from the complete picker
    # before allowing the fallback path to run.
    if family:
        for preset_id, label in _preset_choice_pairs_for_family():
            if requested == preset_id or requested == label:
                return preset_id
    return requested


def _resolve_runtime_preset(preset_id: str, fallback_family: str) -> tuple[dict[str, Any], str]:
    return get_vlm_prompt_preset(
        _preset_id_from_choice(preset_id, fallback_family),
        fallback_family=fallback_family,
    )


def _merge_status(base: str, extra: str) -> str:
    base_text = str(base or "").strip()
    extra_text = str(extra or "").strip()
    if not extra_text:
        return base_text
    if not base_text:
        return extra_text
    return f"{base_text} | {extra_text}"


def _build_internal_scan_request(
    *,
    root_folder: str,
    preset_id: str,
    overwrite_mode: str,
    scan_limit: int,
    model_name: str,
    mmproj_name: str,
    timeout_seconds: int = 0,
    n_ctx: int,
    n_gpu_layers: int,
    temperature: float | None,
    top_p: float | None,
    max_tokens: int | None,
    threads: int,
    batch_size: int,
    debug_mode: bool,
    write_scan_report: str,
    model_path_resolved: str = "",
    mmproj_path_resolved: str = "",
    preset_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "root_folder": root_folder,
        "preset_id": preset_id,
        "overwrite_mode": overwrite_mode,
        "scan_limit": int(scan_limit),
        "write_scan_report": write_scan_report,
        "model_name": model_name,
        "mmproj_name": mmproj_name,
        "model_path_resolved": str(model_path_resolved or ""),
        "mmproj_path_resolved": str(mmproj_path_resolved or ""),
        "timeout_seconds": INTERNAL_RUNTIME_REQUEST_TIMEOUT_SECONDS,
        "n_ctx": int(n_ctx),
        "n_gpu_layers": int(n_gpu_layers),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "threads": int(threads),
        "batch_size": int(batch_size),
        "debug_mode": bool(debug_mode),
        "parent_process_id": os.getpid(),
    }
    if isinstance(preset_payload, dict):
        payload["preset"] = dict(preset_payload)
    return payload


def _run_internal_scan_in_process(
    *,
    request: dict[str, Any],
    keep_model_loaded: bool,
    unload_on_complete: bool,
) -> dict[str, Any]:
    preset_id = str(request.get("preset_id", "")).strip()
    summary: dict[str, Any]
    try:
        preset_raw = request.get("preset")
        preset = dict(preset_raw) if isinstance(preset_raw, dict) else None
        status_warning = ""
        if preset is None:
            preset, status_warning = _resolve_runtime_preset(preset_id, "sdxl")
        if not str(request.get("model_name", "")).strip():
            summary = _empty_scan_error(preset_id, "model_name is required for internal GGUF mode")
        elif not str(request.get("mmproj_name", "")).strip():
            summary = _empty_scan_error(
                preset_id,
                "mmproj_name is required for internal GGUF mode. Use auto-pair or select manually.",
            )
        else:
            preset_temperature, preset_top_p, preset_max_tokens = get_preset_generation_settings(preset)
            raw_temperature = request.get("temperature", None)
            raw_top_p = request.get("top_p", None)
            raw_max_tokens = request.get("max_tokens", None)
            effective_temperature = preset_temperature if raw_temperature is None else float(raw_temperature)
            effective_top_p = preset_top_p if raw_top_p is None else float(raw_top_p)
            effective_max_tokens = preset_max_tokens if raw_max_tokens is None else int(raw_max_tokens)
            summary = scan_images_with_preset(
                root_folder=str(request.get("root_folder", "")),
                preset=preset,
                overwrite_mode=str(request.get("overwrite_mode", OVERWRITE_SKIP_EXISTING)),
                backend_mode=BACKEND_GGUF,
                gguf_model_name="",
                timeout_seconds=int(request.get("timeout_seconds", 180)),
                scan_limit=int(request.get("scan_limit", 0)),
                runtime_mode=RUNTIME_MODE_INTERNAL,
                internal_model_name=str(request.get("model_name", "")),
                internal_mmproj_name=str(request.get("mmproj_name", "")),
                internal_model_path_override=str(request.get("model_path_resolved", "")).strip(),
                internal_mmproj_path_override=str(request.get("mmproj_path_resolved", "")).strip(),
                internal_n_ctx=int(request.get("n_ctx", 4096)),
                internal_n_gpu_layers=int(request.get("n_gpu_layers", -1)),
                internal_temperature=effective_temperature,
                internal_top_p=effective_top_p,
                internal_max_tokens=effective_max_tokens,
                internal_threads=int(request.get("threads", 0)),
                internal_batch_size=int(request.get("batch_size", 512)),
                internal_keep_model_loaded=keep_model_loaded,
                internal_unload_on_complete=unload_on_complete,
                internal_debug_mode=bool(request.get("debug_mode", False)),
            )
            if status_warning:
                existing = summary.get("warnings", [])
                warnings = list(existing) if isinstance(existing, list) else []
                warnings.append({"warning": status_warning})
                summary["warnings"] = warnings
    except Exception as exc:
        summary = _empty_scan_error(preset_id, f"internal scan execution failed: {exc}")
    return summary


def _tail_text(text: str, limit: int = 4000) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[-limit:]


def _latest_sidecar_change_ns(root_folder: str, baseline: dict[Path, int]) -> int | None:
    """Return the newest sidecar change since the worker was launched."""
    try:
        root = Path(root_folder).expanduser().resolve()
        if not root.is_dir():
            return None
        latest: int | None = None
        for sidecar_path in root.rglob("*.json"):
            try:
                stamp = sidecar_path.stat().st_mtime_ns
            except OSError:
                continue
            previous = baseline.get(sidecar_path)
            if previous is None or stamp > previous:
                latest = stamp if latest is None else max(latest, stamp)
        return latest
    except OSError:
        return None


def _sidecar_snapshot(root_folder: str) -> dict[Path, int]:
    try:
        root = Path(root_folder).expanduser().resolve()
        if not root.is_dir():
            return {}
        return {
            path: path.stat().st_mtime_ns
            for path in root.rglob("*.json")
            if path.is_file()
        }
    except OSError:
        return {}


def _raise_if_execution_interrupted() -> None:
    """Raise ComfyUI's normal interruption exception when Cancel was pressed."""
    try:
        from comfy import model_management  # type: ignore

        model_management.throw_exception_if_processing_interrupted()
    except ImportError:
        # Tests and diagnostics can invoke this helper without a live server.
        return


def _stop_worker_process(process: Any | None) -> None:
    """Best-effort shutdown for the one process that owns llama.cpp and the GPU."""
    if process is None:
        return
    try:
        if process.poll() is not None:
            return
    except Exception:
        pass
    try:
        process.kill()
    except Exception:
        try:
            process.terminate()
        except Exception:
            return
    try:
        process.wait(timeout=5)
    except TypeError:
        try:
            process.wait()
        except Exception:
            pass
    except Exception:
        pass


def _run_internal_scan_subprocess(
    *,
    request: dict[str, Any],
    timeout_seconds: int = 0,
) -> dict[str, Any]:
    preset_id = str(request.get("preset_id", "")).strip()
    worker_path = Path(__file__).resolve().parent / "gpm_vlm_internal_worker.py"
    start_ts = time.time()
    baseline = _sidecar_snapshot(str(request.get("root_folder", "")))
    # Windows security/indexing tools can briefly retain a just-closed worker
    # log handle.  The logs are diagnostic-only, so never let their cleanup
    # turn an otherwise completed scan into a node failure.
    with tempfile.TemporaryDirectory(prefix="gpm_internal_worker_", ignore_cleanup_errors=True) as temp_dir:
        temp_root = Path(temp_dir)
        request_path = temp_root / "request.json"
        output_path = temp_root / "output.json"
        stdout_path = temp_root / "stdout.log"
        stderr_path = temp_root / "stderr.log"
        journal_path = temp_root / "progress.jsonl"
        worker_request = dict(request, progress_journal_path=str(journal_path))
        request_path.write_text(json.dumps(worker_request, ensure_ascii=False, indent=2), encoding="utf-8")

        def progress_events() -> list[dict[str, Any]]:
            events = []
            try:
                with journal_path.open("r", encoding="utf-8") as journal:
                    for line in journal:
                        try:
                            event = json.loads(line)
                            if isinstance(event, dict) and event.get("path") and event.get("kind"):
                                events.append(event)
                        except json.JSONDecodeError:
                            continue
            except OSError:
                pass
            return events

        cmd = [
            sys.executable,
            str(worker_path),
            "--request-json",
            str(request_path),
            "--output-json",
            str(output_path),
        ]
        process: Any | None = None
        try:
            with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open("w", encoding="utf-8") as stderr_handle:
                process = subprocess.Popen(
                    cmd,
                    cwd=str(Path(__file__).resolve().parent),
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    text=True,
                )
                last_progress_at = start_ts
                observed_progress = False
                progress_intervals: list[float] = []
                while process.poll() is None:
                    _raise_if_execution_interrupted()
                    time.sleep(WATCHDOG_POLL_SECONDS)
                    _raise_if_execution_interrupted()
                    changed_ns = _latest_sidecar_change_ns(str(request.get("root_folder", "")), baseline)
                    now = time.time()
                    if changed_ns is not None:
                        if observed_progress:
                            progress_intervals.append(now - last_progress_at)
                            progress_intervals = progress_intervals[-8:]
                        observed_progress = True
                        last_progress_at = now
                        baseline = _sidecar_snapshot(str(request.get("root_folder", "")))
                        continue
                    if not observed_progress:
                        if now - start_ts <= WATCHDOG_STARTUP_GRACE_SECONDS:
                            continue
                        _stop_worker_process(process)
                        summary = _empty_scan_error(preset_id, "internal scan worker stalled before producing scan output")
                        summary["worker_return_code"] = None
                        summary["worker_elapsed_seconds"] = round(now - start_ts, 3)
                        summary["worker_stalled"] = True
                        summary["worker_progress_seen"] = False
                        summary["progress_events"] = progress_events()
                        return summary
                    average_interval = sum(progress_intervals) / len(progress_intervals) if progress_intervals else 4.0
                    idle_limit = min(
                        WATCHDOG_MAX_IDLE_SECONDS,
                        max(WATCHDOG_MIN_IDLE_SECONDS, average_interval * 3.0),
                    )
                    if now - last_progress_at > idle_limit:
                        _stop_worker_process(process)
                        summary = _empty_scan_error(preset_id, "internal scan worker stalled while processing an image")
                        summary["worker_return_code"] = None
                        summary["worker_elapsed_seconds"] = round(now - start_ts, 3)
                        summary["worker_stalled"] = True
                        summary["worker_progress_seen"] = True
                        summary["worker_idle_limit_seconds"] = round(idle_limit, 3)
                        summary["progress_events"] = progress_events()
                        return summary
                # poll() has observed completion, but wait() releases the OS
                # process handle before TemporaryDirectory cleans the logs.
                wait_fn = getattr(process, "wait", None)
                if callable(wait_fn):
                    wait_fn()
                completed_return_code = int(process.returncode or 0)
        except Exception as exc:
            _stop_worker_process(process)
            elapsed = round(time.time() - start_ts, 3)
            summary = _empty_scan_error(preset_id, f"internal scan worker launch failed: {exc}")
            summary["worker_return_code"] = None
            summary["worker_elapsed_seconds"] = elapsed
            return summary
        except BaseException:
            # InterruptProcessingException inherits BaseException. Let it
            # reach ComfyUI so the normal cancelled status is displayed.
            _stop_worker_process(process)
            raise

        stdout_tail = _tail_text(stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else "")
        stderr_tail = _tail_text(stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else "")

        elapsed = round(time.time() - start_ts, 3)
        if not output_path.exists():
            summary = _empty_scan_error(preset_id, "internal scan worker did not produce output JSON")
            summary["worker_return_code"] = completed_return_code
            summary["worker_elapsed_seconds"] = elapsed
            summary["worker_stdout_tail"] = stdout_tail
            summary["worker_stderr_tail"] = stderr_tail
            return summary

        try:
            loaded = json.loads(output_path.read_text(encoding="utf-8"))
        except Exception as exc:
            summary = _empty_scan_error(preset_id, f"internal scan worker output JSON is invalid: {exc}")
            summary["worker_return_code"] = completed_return_code
            summary["worker_elapsed_seconds"] = elapsed
            summary["worker_stdout_tail"] = stdout_tail
            summary["worker_stderr_tail"] = stderr_tail
            return summary

        if not isinstance(loaded, dict):
            summary = _empty_scan_error(preset_id, "internal scan worker output JSON is not an object")
            summary["worker_return_code"] = completed_return_code
            summary["worker_elapsed_seconds"] = elapsed
            summary["worker_stdout_tail"] = stdout_tail
            summary["worker_stderr_tail"] = stderr_tail
            return summary

        loaded["worker_return_code"] = completed_return_code
        loaded["worker_elapsed_seconds"] = elapsed
        loaded["progress_events"] = progress_events()
        if completed_return_code != 0:
            loaded["worker_failed"] = True
            loaded["worker_exit_error"] = f"internal scan worker exited with nonzero code ({completed_return_code})"
            if stdout_tail:
                loaded["worker_stdout_tail"] = stdout_tail
            if stderr_tail:
                loaded["worker_stderr_tail"] = stderr_tail
        return loaded


_DEFAULT_RUN_INTERNAL_SCAN_SUBPROCESS = _run_internal_scan_subprocess


def _normalize_execution_mode(execution_mode: str) -> str:
    label = str(execution_mode or "").strip().upper()
    if label.startswith("IN_PROCESS"):
        return "in_process"
    return "subprocess"


def _combine_worker_batch_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Present a normal or timeout-recovery worker run as one scanner result."""
    if not summaries:
        return _empty_scan_error("", "internal scan did not produce a worker summary")
    if len(summaries) == 1:
        return summaries[0]

    combined = dict(summaries[-1])
    combined["batch_count"] = len(summaries)
    combined["worker_batch_size"] = INTERNAL_WORKER_IMAGE_BATCH_SIZE
    combined["processed"] = sum(int(item.get("processed", 0) or 0) for item in summaries)
    combined["failed"] = sum(int(item.get("failed", 0) or 0) for item in summaries)
    combined["total_found"] = max(int(item.get("total_found", 0) or 0) for item in summaries)
    combined["skipped"] = max(0, combined["total_found"] - combined["processed"] - combined["failed"])
    combined["worker_elapsed_seconds"] = round(
        sum(float(item.get("worker_elapsed_seconds", 0) or 0) for item in summaries), 3
    )
    combined["batch_has_more"] = bool(summaries[-1].get("batch_has_more", False))
    combined["failures"] = [
        failure
        for item in summaries
        for failure in item.get("failures", [])
        if isinstance(failure, dict)
    ]
    combined["warnings"] = [
        warning
        for item in summaries
        for warning in item.get("warnings", [])
        if isinstance(warning, dict)
    ]
    return combined


def _run_internal_scan(
    *,
    root_folder: str,
    preset_id: str,
    overwrite_mode: str,
    scan_limit: int,
    write_scan_report: str,
    preset_payload: dict[str, Any] | None = None,
    model_name: str,
    mmproj_name: str,
    timeout_seconds: int = 0,
    n_ctx: int,
    n_gpu_layers: int,
    temperature: float | None,
    top_p: float | None,
    max_tokens: int | None,
    threads: int,
    batch_size: int,
    keep_model_loaded: bool,
    unload_on_complete: bool,
    debug_mode: bool,
    node_runtime_lifecycle_mode: str,
    execution_mode: str,
) -> tuple[str, str]:
    def _restore_subprocess_runner() -> None:
        if _run_internal_scan_subprocess is not _DEFAULT_RUN_INTERNAL_SCAN_SUBPROCESS:
            globals()["_run_internal_scan_subprocess"] = _DEFAULT_RUN_INTERNAL_SCAN_SUBPROCESS

    normalized_execution_mode = _normalize_execution_mode(execution_mode)
    lifecycle_fields = {
        "internal_keep_model_loaded_requested": bool(keep_model_loaded),
        "internal_unload_on_complete_requested": bool(unload_on_complete),
        "node_runtime_lifecycle_mode": str(node_runtime_lifecycle_mode).strip() or "internal_unknown",
        "internal_execution_mode": normalized_execution_mode,
    }
    resolved_model_path, resolved_mmproj_path, resolve_error = resolve_model_and_mmproj_paths(
        model_name=model_name,
        mmproj_name=mmproj_name,
    )
    if resolve_error and normalized_execution_mode != "in_process":
        summary = _empty_scan_error(preset_id, resolve_error)
        summary.update(lifecycle_fields)
        if write_scan_report == WRITE_SCAN_REPORT_ON:
            report_error = _write_scan_report(summary)
            if report_error:
                summary["report_write_error"] = report_error
        status_text = _build_internal_status_text(summary)
        report_error = str(summary.get("report_write_error", "")).strip()
        if report_error:
            status_text = f"{status_text} | Report: {report_error}"
        _restore_subprocess_runner()
        return json.dumps(summary, indent=2, ensure_ascii=False), status_text
    if (resolved_model_path is None or resolved_mmproj_path is None) and normalized_execution_mode != "in_process":
        summary = _empty_scan_error(preset_id, "internal runtime model selection failed")
        summary.update(lifecycle_fields)
        _restore_subprocess_runner()
        return json.dumps(summary, indent=2, ensure_ascii=False), _build_internal_status_text(summary)

    request = _build_internal_scan_request(
        root_folder=root_folder,
        preset_id=preset_id,
        overwrite_mode=overwrite_mode,
        scan_limit=scan_limit,
        model_name=model_name,
        mmproj_name=mmproj_name,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        threads=threads,
        batch_size=batch_size,
        debug_mode=debug_mode,
        write_scan_report=write_scan_report,
        model_path_resolved=str(resolved_model_path) if resolved_model_path is not None else "",
        mmproj_path_resolved=str(resolved_mmproj_path) if resolved_mmproj_path is not None else "",
        preset_payload=preset_payload,
    )
    if normalized_execution_mode == "subprocess":
        subprocess_runner = _run_internal_scan_subprocess
        remaining = max(0, int(scan_limit))
        worker_summaries: list[dict[str, Any]] = []
        deferred_timeout_candidates = 0
        recovered_events: list[dict[str, Any]] = []
        resume_excluded_paths: set[str] = set()
        journal_recovery = False
        while True:
            batch_request = dict(request)
            # Keep the model loaded for the normal whole scan.  A finite user
            # limit is still honored as one worker request.
            batch_request["scan_limit"] = remaining if remaining > 0 else 0
            batch_request["skip_first_eligible"] = 0 if journal_recovery else deferred_timeout_candidates
            batch_request["resume_excluded_paths"] = list(resume_excluded_paths)
            batch_request["stop_before_next_candidate"] = bool(journal_recovery and scan_limit > 0 and remaining == 0)
            batch_summary = subprocess_runner(request=batch_request, timeout_seconds=0)
            if not isinstance(batch_summary, dict):
                batch_summary = _empty_scan_error(preset_id, "internal scan returned invalid worker summary payload")

            # A hard-killed worker cannot report which image it was processing.
            # Completed images have sidecars and are skipped on the next worker;
            # therefore the first remaining eligible image is the stalled one.
            # Defer it only for this execution, then continue the folder.  It is
            # intentionally left without a sidecar so a later rescan can retry it.
            if bool(batch_summary.get("worker_stalled", False)) and bool(batch_summary.get("worker_progress_seen", False)):
                events = batch_summary.pop("progress_events", [])
                terminal = {str(e.get("path", "")).casefold() for e in events
                            if e.get("kind") in {"processed", "failed", "skipped"}}
                active = next((e for e in reversed(events) if e.get("kind") == "started"
                               and str(e.get("path", "")).casefold() not in terminal), None)
                if events and (active or terminal):
                    journal_recovery = True
                    if remaining > 0:
                        remaining = max(0, remaining - sum(e.get("kind") == "started" for e in events))
                    recovered_events.extend(e for e in events if e.get("kind") in {"processed", "failed", "skipped"})
                    if active:
                        recovered_events.append({"kind": "skipped", "path": active["path"],
                                                 "detail": "deferred after worker timeout"})
                        deferred_timeout_candidates += 1
                    resume_excluded_paths.update(str(e["path"]) for e in recovered_events if e.get("path"))
                else:
                    deferred_timeout_candidates += 1
                continue
            if journal_recovery:
                recovered_events.extend(batch_summary.pop("progress_events", []))
            else:
                batch_summary.pop("progress_events", None)
            worker_summaries.append(batch_summary)

            candidates_started = max(0, int(batch_summary.get("batch_candidates_started", 0) or 0))
            if remaining > 0:
                remaining = max(0, remaining - candidates_started)
            if (
                not bool(batch_summary.get("ok", False))
                or not bool(batch_summary.get("batch_has_more", False))
                or (scan_limit > 0 and remaining == 0)
                or candidates_started == 0
            ):
                break
        summary = _combine_worker_batch_summaries(worker_summaries)
        if journal_recovery and bool(summary.get("ok", False)):
            outcomes = {}
            for event in recovered_events:
                if event.get("kind") in {"processed", "failed", "skipped"} and event.get("path"):
                    outcomes[str(event["path"]).casefold()] = event
            summary["processed"] = sum(e["kind"] == "processed" for e in outcomes.values())
            summary["failed"] = sum(e["kind"] == "failed" for e in outcomes.values())
            summary["skipped"] = sum(e["kind"] == "skipped" for e in outcomes.values())
            summary["failures"] = [{"path": e["path"], "error": e.get("detail", "")}
                                   for e in outcomes.values() if e["kind"] == "failed"]
            summary["skipped_files"] = [{"path": e["path"], "reason": e.get("detail", "")}
                                        for e in outcomes.values() if e["kind"] == "skipped"]
        if deferred_timeout_candidates:
            warnings = summary.get("warnings", [])
            warnings = list(warnings) if isinstance(warnings, list) else []
            warnings.append(
                {
                    "warning": (
                        f"deferred {deferred_timeout_candidates} image(s) after a stalled worker; "
                        "they remain eligible for a later rescan"
                    )
                }
            )
            summary["warnings"] = warnings
            summary["deferred_timeout_candidates"] = deferred_timeout_candidates
        _restore_subprocess_runner()
    else:
        summary = _run_internal_scan_in_process(
            request=request,
            keep_model_loaded=keep_model_loaded,
            unload_on_complete=unload_on_complete,
        )
    if not isinstance(summary, dict):
        summary = _empty_scan_error(preset_id, "internal scan returned invalid summary payload")
    summary.update(lifecycle_fields)

    if write_scan_report == WRITE_SCAN_REPORT_ON:
        report_error = _write_scan_report(summary)
        if report_error:
            summary["report_write_error"] = report_error

    status_text = _build_internal_status_text(summary)
    report_error = str(summary.get("report_write_error", "")).strip()
    if report_error:
        status_text = f"{status_text} | Report: {report_error}"

    _restore_subprocess_runner()
    return json.dumps(summary, indent=2, ensure_ascii=False), status_text


class GPMVLMScannerInternal:
    @classmethod
    def INPUT_TYPES(cls):
        model_choices = _model_choices()
        mmproj_choices = _mmproj_choices()
        default_mmproj = AUTO_MMPROJ_OPTION if AUTO_MMPROJ_OPTION in mmproj_choices else mmproj_choices[0]
        return {
            "required": {
                "root_folder": ("STRING", {"default": "", "multiline": False}),
                # The basic scanner runs one selected preset at a time, so it
                # must expose every available family rather than SDXL only.
                "prompt_preset": (_preset_choices_for_family(), {"default": _preset_choice_default("sdxl")}),
                "overwrite_mode": (
                    [OVERWRITE_SKIP_EXISTING, OVERWRITE_FAMILY],
                    {"default": OVERWRITE_SKIP_EXISTING},
                ),
                "scan_limit": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1}),
                "write_scan_report": (WRITE_SCAN_REPORT_MODES, {"default": WRITE_SCAN_REPORT_OFF}),
                "model_name": (model_choices, {"default": model_choices[0]}),
                "mmproj_name": (mmproj_choices, {"default": default_mmproj}),
                "debug_mode": (["OFF", "ON"], {"default": "OFF"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("summary_json", "status_text")
    FUNCTION = "scan"
    # A scan is an action, not merely a value transform. Marking it as an
    # output node lets ComfyUI and group-queue extensions run it directly.
    OUTPUT_NODE = True
    CATEGORY = "GPM"

    def scan(
        self,
        root_folder: str,
        prompt_preset: str = "builtin-sdxl",
        overwrite_mode: str = OVERWRITE_SKIP_EXISTING,
        scan_limit: int = 0,
        write_scan_report: str = WRITE_SCAN_REPORT_OFF,
        model_name: str = "",
        mmproj_name: str = "",
        timeout_seconds: int = 0,
        debug_mode: str = "OFF",
        **_legacy_kwargs: Any,
    ):
        preset_id = str(_legacy_kwargs.get("preset_id", "")).strip() or str(prompt_preset or "").strip()
        preset, preset_warning = _resolve_runtime_preset(preset_id, "sdxl")
        summary_json, status_text = _run_internal_scan(
            root_folder=root_folder,
            preset_id=str(preset.get("id", preset_id)),
            overwrite_mode=overwrite_mode,
            scan_limit=scan_limit,
            write_scan_report=write_scan_report,
            preset_payload=preset,
            model_name=model_name,
            mmproj_name=mmproj_name,
            n_ctx=4096,
            n_gpu_layers=-1,
            temperature=None,
            top_p=None,
            max_tokens=None,
            threads=0,
            batch_size=512,
            keep_model_loaded=True,
            unload_on_complete=True,
            debug_mode=debug_mode == "ON",
            node_runtime_lifecycle_mode="basic_internal_fixed_defaults",
            execution_mode=EXECUTION_MODE_SUBPROCESS,
        )
        return summary_json, _merge_status(status_text, preset_warning)


class GPMVLMScannerInternalAdvanced:
    @classmethod
    def INPUT_TYPES(cls):
        model_choices = _model_choices()
        mmproj_choices = _mmproj_choices()
        default_mmproj = AUTO_MMPROJ_OPTION if AUTO_MMPROJ_OPTION in mmproj_choices else mmproj_choices[0]
        return {
            "required": {
                "root_folder": ("STRING", {"default": "", "multiline": False}),
                "scan_sdxl": (["ON", "OFF"], {"default": "ON"}),
                "scan_pony": (["ON", "OFF"], {"default": "OFF"}),
                "scan_natural": (["ON", "OFF"], {"default": "OFF"}),
                "sdxl_preset": (_preset_choices_for_family("sdxl"), {"default": _preset_choice_default("sdxl")}),
                "pony_preset": (_preset_choices_for_family("pony"), {"default": _preset_choice_default("pony")}),
                "natural_preset": (
                    _preset_choices_for_family("natural"),
                    {"default": _preset_choice_default("natural")},
                ),
                "overwrite_mode": (
                    [OVERWRITE_SKIP_EXISTING, OVERWRITE_FAMILY],
                    {"default": OVERWRITE_SKIP_EXISTING},
                ),
                "scan_limit": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1}),
                "write_scan_report": (WRITE_SCAN_REPORT_MODES, {"default": WRITE_SCAN_REPORT_OFF}),
                "model_name": (model_choices, {"default": model_choices[0]}),
                "mmproj_name": (mmproj_choices, {"default": default_mmproj}),
                "n_ctx": ("INT", {"default": 4096, "min": 256, "max": 32768, "step": 256}),
                "n_gpu_layers": ("INT", {"default": -1, "min": -1, "max": 200, "step": 1}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_tokens": ("INT", {"default": 512, "min": 32, "max": 2048, "step": 1}),
                "threads": ("INT", {"default": 0, "min": 0, "max": 128, "step": 1}),
                "batch_size": ("INT", {"default": 512, "min": 32, "max": 8192, "step": 32}),
                "debug_mode": (["OFF", "ON"], {"default": "OFF"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("summary_json", "status_text")
    FUNCTION = "scan"
    OUTPUT_NODE = True
    CATEGORY = "GPM"

    def scan(
        self,
        root_folder: str,
        scan_sdxl: str = "ON",
        scan_pony: str = "OFF",
        scan_natural: str = "OFF",
        sdxl_preset: str = "builtin-sdxl",
        pony_preset: str = "builtin-pony",
        natural_preset: str = "builtin-natural-language",
        overwrite_mode: str = OVERWRITE_SKIP_EXISTING,
        scan_limit: int = 0,
        write_scan_report: str = WRITE_SCAN_REPORT_OFF,
        model_name: str = "",
        mmproj_name: str = "",
        timeout_seconds: int = 0,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_tokens: int = 512,
        threads: int = 0,
        batch_size: int = 512,
        debug_mode: str = "OFF",
        **_legacy_kwargs: Any,
    ):
        selected: list[tuple[str, str, str]] = []
        if str(scan_sdxl).upper() == "ON":
            selected.append(("SDXL", str(sdxl_preset), "sdxl"))
        if str(scan_pony).upper() == "ON":
            selected.append(("Pony", str(pony_preset), "pony"))
        if str(scan_natural).upper() == "ON":
            selected.append(("Natural Language", str(natural_preset), "natural"))
        legacy_preset_id = str(_legacy_kwargs.get("preset_id", "")).strip()
        if legacy_preset_id and not selected:
            selected.append(("SDXL", legacy_preset_id, "sdxl"))
        if not selected:
            selected.append(("SDXL", str(sdxl_preset), "sdxl"))

        summaries: list[dict[str, Any]] = []
        status_parts: list[str] = []
        for family_label, selected_preset_id, fallback_family in selected:
            preset, preset_warning = _resolve_runtime_preset(selected_preset_id, fallback_family)
            summary_json, status_text = _run_internal_scan(
                root_folder=root_folder,
                preset_id=str(preset.get("id", selected_preset_id)),
                overwrite_mode=overwrite_mode,
                scan_limit=scan_limit,
                write_scan_report=write_scan_report,
                preset_payload=preset,
                model_name=model_name,
                mmproj_name=mmproj_name,
                n_ctx=n_ctx,
                n_gpu_layers=n_gpu_layers,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                threads=threads,
                batch_size=batch_size,
                keep_model_loaded=True,
                unload_on_complete=True,
                debug_mode=debug_mode == "ON",
                node_runtime_lifecycle_mode="advanced_internal_subprocess_fixed_defaults",
                execution_mode=EXECUTION_MODE_SUBPROCESS,
            )
            parsed = json.loads(summary_json)
            parsed["requested_family"] = family_label
            summaries.append(parsed)
            status_parts.append(
                _merge_status(f"{family_label}: {status_text}", preset_warning)
            )
            if not bool(parsed.get("ok", False)):
                break

        if len(summaries) == 1:
            return json.dumps(summaries[0], indent=2, ensure_ascii=False), status_parts[0]

        aggregate = {
            "ok": all(bool(item.get("ok", False)) for item in summaries),
            "scan_runs": summaries,
            "processed_total": sum(int(item.get("processed", 0)) for item in summaries),
            "failed_total": sum(int(item.get("failed", 0)) for item in summaries),
            "skipped_total": sum(int(item.get("skipped", 0)) for item in summaries),
        }
        return json.dumps(aggregate, indent=2, ensure_ascii=False), " || ".join(status_parts)

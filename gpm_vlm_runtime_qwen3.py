"""Experimental isolated llama.cpp backend for Qwen3-VL and Qwen3.5 GGUF pairs."""
from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

from .gpm_qwen3_process import ContainedProcess
from .gpm_vlm_runtime_api import generate_with_openai_compatible_api
from .gpm_vlm_runtime_base import GPMVLMRuntime, RUNTIME_MODE_INTERNAL
from .gpm_gguf_metadata import read_metadata

MODEL_NAME = "huihui-qwen3-vl-4b-instruct-abliterated-q4_k_m.gguf"
MODEL_8B_NAME = "huihui-qwen3-vl-8b-instruct-abliterated-q4_k_m.gguf"


def model_family(path: Path) -> str:
    path = Path(path)
    if not path.is_absolute():
        from .gpm_vlm_model_discovery import _resolve_models_root
        root = _resolve_models_root()
        if root is not None:
            path = root / path
    architecture = str(read_metadata(path).get("general.architecture", "")).lower()
    return {"qwen3vl": "Qwen3-VL", "qwen35": "Qwen3.5"}.get(architecture, "")


def is_supported_model(path: Path) -> bool:
    return bool(model_family(path))


class GPMQwen3Runtime(GPMVLMRuntime):
    runtime_mode = RUNTIME_MODE_INTERNAL

    def __init__(self, model_name: str, config):
        self.model_name = model_name
        self.config = config
        self.child = None
        self.log = None
        self.api_url = ""
        self.api_key = ""

    def start(self) -> tuple[bool, str]:
        try:
            if os.environ.get("GPM_INTERNAL_WORKER_PROCESS") != "1":
                return False, "Qwen3 requires the dedicated scanner subprocess; in-process execution is not supported."
            model = Path(self.config.model_path)
            projector = Path(self.config.mmproj_path)
            family = model_family(model)
            model_metadata = read_metadata(model)
            projector_metadata = read_metadata(projector)
            if not family:
                return False, "Unsupported model architecture: select a Qwen3-VL or Qwen3.5 vision GGUF."
            if projector_metadata.get("clip.projector_type") != "qwen3vl_merger":
                return False, "The selected projector is not a compatible Qwen3 vision projector."
            expected_dim = model_metadata.get("qwen35.embedding_length" if family == "Qwen3.5" else "qwen3vl.embedding_length")
            projector_dim = projector_metadata.get("clip.vision.projection_dim")
            if expected_dim and projector_dim and expected_dim != projector_dim:
                return False, "Model and projector dimensions do not match; select the matching projector."
            root = Path(__file__).resolve().parent / "qwen3_runtime"
            server = Path(os.environ.get("GPM_QWEN3_SERVER", str(root / "runtime" / "llama-server.exe")))
            cuda = Path(os.environ.get("GPM_QWEN3_CUDA_DIR", str(root / "cuda")))
            if not server.is_file():
                return False, (f"Qwen3 runtime executable not found: {server}. "
                               "Run python setup_qwen3_runtime.py in the GPM folder to install it; "
                               "see docs/setup.md for manual setup or repair.")
            env = dict(os.environ)
            env["PATH"] = str(cuda) + os.pathsep + env.get("PATH", "")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            self.api_url = f"http://127.0.0.1:{port}"
            self.api_key = secrets.token_urlsafe(32)
            self.log = tempfile.TemporaryFile(mode="w+b")
            args = [str(server), "-m", str(model), "--mmproj", str(projector),
                    "--host", "127.0.0.1", "--port", str(port), "--api-key", self.api_key,
                    "-c", str(self.config.n_ctx), "-b", str(self.config.batch_size),
                    "-ngl", ("all" if self.config.n_gpu_layers < 0 else str(self.config.n_gpu_layers)), "-np", "1"]
            if family == "Qwen3.5":
                args += ["--chat-template-kwargs", '{"enable_thinking":false}']
            if self.config.threads > 0:
                args += ["-t", str(self.config.threads)]
            self.child = ContainedProcess(args, env=env, stdout=self.log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 150
            while time.monotonic() < deadline:
                if self.child.process.poll() is not None:
                    self.log.seek(0, 2)
                    self.log.seek(max(0, self.log.tell() - 2000))
                    return False, ("Qwen3 server exited during startup; check runtime DLLs, GPU driver, and model. "
                                   "Run python setup_qwen3_runtime.py --repair if the runtime is incomplete. "
                                   "Details: " + self.log.read().decode(errors="replace"))
                try:
                    with urlopen(self.api_url + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            return True, ""
                except Exception:
                    time.sleep(0.5)
            return False, "Qwen3 server did not finish starting."
        except Exception as exc:
            return False, f"Qwen3 server startup failed: {exc}"

    def stop(self) -> None:
        try:
            if self.child is not None:
                self.child.close()
        finally:
            if self.log is not None:
                self.log.close()
                self.log = None

    def generate(self, image_path: Path, preset: dict) -> tuple[str, str, str]:
        settings = dict(preset, temperature=self.config.temperature,
                        top_p=self.config.top_p, max_tokens=self.config.max_tokens)
        person, scene, error = generate_with_openai_compatible_api(
            self.api_url + "/v1/chat/completions", self.model_name, 3600, image_path, settings, self.api_key)
        if "backend did not return strict JSON" in error:
            error = error.replace("backend did not return strict JSON", "internal runtime did not return strict JSON")
        return person, scene, error

    def cleanup_metadata(self) -> dict:
        return {"requested": True,
                "active_runtime_released": self.child is None or self.child.process.poll() is not None,
                "cached_runtime_cleared": True}

    def summary_metadata(self) -> dict:
        return {"model_name": self.model_name, "runtime_mode": RUNTIME_MODE_INTERNAL,
                "detected_model_family": model_family(Path(self.config.model_path)), "backend_status": "ok",
                "debug_mode": bool(self.config.debug_mode)}

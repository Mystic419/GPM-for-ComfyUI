"""Install the optional isolated Qwen3 llama.cpp runtime (Windows NVIDIA)."""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "qwen3_runtime"
BASE = "https://github.com/ggml-org/llama.cpp/releases/download/b12843/"
ASSETS = {
    "llama-b12843-bin-win-cuda-13.5-x64.zip": "9ae93d86884d4defa4a628b2d90954492160775878712cc7bc09a3e5cb959bae",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
}


def probe(server: Path, cuda: Path) -> tuple[bool, str]:
    if not server.is_file():
        return False, f"Missing executable: {server}"
    env = os.environ.copy()
    env["PATH"] = str(cuda) + os.pathsep + str(server.parent) + os.pathsep + env.get("PATH", "")
    try:
        result = subprocess.run([str(server), "--list-devices"], env=env, capture_output=True,
                                text=True, errors="replace", timeout=25,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"Executable could not start or timed out: {exc}"
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode:
        return False, f"Runtime failed (exit {result.returncode}); check supporting DLLs: {output[-500:]}"
    if not re.search(r"(?im)^\s*CUDA\d+\s*:", output):
        return False, f"Runtime started but no CUDA backend/device was detected; check CUDA DLLs and driver: {output[-500:]}"
    return True, "Runtime started and reported a CUDA device."


def hardware() -> tuple[bool, str]:
    if sys.platform != "win32" or platform.machine().lower() not in {"amd64", "x86_64"}:
        return False, "Automatic Qwen3 setup currently supports Windows x64 NVIDIA systems only."
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "No usable NVIDIA CUDA device was detected."
        capability = tuple(torch.cuda.get_device_capability(0))
        name = torch.cuda.get_device_name(0)
        if capability not in {(8, 6), (12, 0)}:
            return False, f"GPU {name} (compute capability {capability}) is not yet validated for automatic setup."
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode or int(result.stdout.strip().splitlines()[0].split('.')[0]) < 580:
            return False, "CUDA 13 requires an NVIDIA driver version 580 or newer; update your driver and retry."
        return True, f"{name}, compute capability {capability}, driver {result.stdout.strip().splitlines()[0]}"
    except Exception as exc:
        return False, f"Could not verify NVIDIA GPU and driver: {exc}"


def download(url: str, output: Path, expected: str) -> None:
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "GPM-Qwen3-setup"})
    with urllib.request.urlopen(request, timeout=60) as response, output.open("wb") as out:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            out.write(block)
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 verification failed for {output.name}")


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            name = item.filename.replace("\\", "/")
            path = PurePosixPath(name)
            win = PureWindowsPath(name)
            if path.is_absolute() or win.is_absolute() or win.drive or ".." in path.parts or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Unsafe archive entry: {item.filename}")
            dest = destination.joinpath(*path.parts)
            if item.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)


def setup(repair: bool = False) -> tuple[bool, str]:
    server = Path(os.environ.get("GPM_QWEN3_SERVER", str(RUNTIME / "runtime" / "llama-server.exe")))
    cuda = Path(os.environ.get("GPM_QWEN3_CUDA_DIR", str(RUNTIME / "cuda")))
    ok, detail = probe(server, cuda)
    if ok:
        return True, f"Existing Qwen3 runtime retained: {detail}"
    if os.environ.get("GPM_QWEN3_SERVER") or os.environ.get("GPM_QWEN3_CUDA_DIR"):
        return False, f"Custom runtime was not changed. {detail} Check GPM_QWEN3_SERVER/GPM_QWEN3_CUDA_DIR."
    if RUNTIME.exists() and not repair:
        return False, f"Existing Qwen3 runtime was not changed. {detail} Run python setup_qwen3_runtime.py --repair to repair it."
    compatible, why = hardware()
    if not compatible:
        return False, why
    print(f"[GPM Qwen3 setup] {why}", flush=True)
    print("[GPM Qwen3 setup] Downloading pinned official llama.cpp b12843 and CUDA DLLs (approximately 630 MB).", flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="gpm_qwen3_install_", dir=ROOT) as tmp:
            temp = Path(tmp)
            staged = temp / "qwen3_runtime"
            for index, (name, digest) in enumerate(ASSETS.items()):
                print(f"[GPM Qwen3 setup] Downloading and verifying {name}...", flush=True)
                path = temp / name
                download(BASE + name, path, digest)
                extract(path, staged / ("runtime" if index == 0 else "cuda"))
            valid, reason = probe(staged / "runtime" / "llama-server.exe", staged / "cuda")
            if not valid:
                return False, f"Downloaded runtime did not pass the startup check: {reason}"
            backup = temp / "previous_runtime"
            had_old = RUNTIME.exists()
            if had_old:
                RUNTIME.rename(backup)
            try:
                staged.rename(RUNTIME)
            except BaseException:
                if had_old:
                    backup.rename(RUNTIME)
                raise
        return True, "Qwen3 runtime installed and CUDA device detected."
    except Exception as exc:
        return False, f"Qwen3 runtime installation failed; existing installation was preserved: {exc}"


if __name__ == "__main__":
    success, message = setup(repair="--repair" in sys.argv[1:])
    print("[GPM Qwen3 setup] " + message)
    raise SystemExit(0 if success else 1)

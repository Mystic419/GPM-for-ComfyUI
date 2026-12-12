import io
import os
import zipfile
from pathlib import Path
from unittest.mock import patch
import pytest
import setup_qwen3_runtime as setup


def test_missing_server(tmp_path):
    ok, message = setup.probe(tmp_path / "llama-server.exe", tmp_path / "cuda")
    assert not ok and "Missing executable" in message


def test_existing_working_runtime_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "RUNTIME", tmp_path / "qwen3_runtime")
    monkeypatch.setattr(setup, "probe", lambda *args: (True, "CUDA device"))
    monkeypatch.setattr(setup, "download", lambda *args: pytest.fail("unexpected download"))
    assert setup.setup()[0]
    assert setup.setup(repair=True)[0]


def test_incomplete_existing_install_not_replaced(tmp_path, monkeypatch):
    root = tmp_path / "qwen3_runtime"
    root.mkdir()
    (root / "keep").write_text("keep")
    monkeypatch.setattr(setup, "RUNTIME", root)
    assert not setup.setup()[0]
    assert (root / "keep").read_text() == "keep"


def test_custom_override_is_never_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "RUNTIME", tmp_path / "runtime")
    monkeypatch.setenv("GPM_QWEN3_SERVER", str(tmp_path / "custom.exe"))
    assert "Custom runtime was not changed" in setup.setup(repair=True)[1]


def test_rejects_unsafe_archives(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../escape", "oops")
    with pytest.raises(ValueError, match="Unsafe"):
        setup.extract(bad, tmp_path / "out")
    assert not (tmp_path / "escape").exists()


def test_rejects_corrupt_download(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *args): self.close()
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda *a, **k: Response(b"wrong"))
    with pytest.raises(ValueError, match="SHA-256"):
        setup.download("https://example.invalid/file", tmp_path / "file", "0" * 64)


def test_failed_or_interrupted_repair_keeps_original(tmp_path, monkeypatch):
    root = tmp_path / "qwen3_runtime"
    root.mkdir()
    (root / "keep").write_text("keep")
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.setattr(setup, "RUNTIME", root)
    monkeypatch.setattr(setup, "hardware", lambda: (True, "test GPU"))
    monkeypatch.setattr(setup, "download", lambda *a: (_ for _ in ()).throw(OSError("interrupted")))
    assert not setup.setup(repair=True)[0]
    assert (root / "keep").read_text() == "keep"
    assert not list(tmp_path.glob("gpm_qwen3_install_*"))


def test_probe_rejects_missing_cuda_despite_success_exit(tmp_path, monkeypatch):
    server = tmp_path / "llama-server.exe"
    server.touch()
    class Result:
        returncode = 0
        stdout = "Available devices: CPU"
        stderr = "failed to load CUDA library"
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: Result())
    ok, message = setup.probe(server, tmp_path / "cuda")
    assert not ok and "no CUDA" in message

@pytest.mark.parametrize("capability,accepted", [((8, 6), True), ((12, 0), True), ((7, 5), False)])
def test_supported_gpu_selection(monkeypatch, capability, accepted):
    import sys
    import types
    cuda = types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda i: capability,
                                 get_device_name=lambda i: "test GPU")
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(setup.sys, "platform", "win32")
    monkeypatch.setattr(setup.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="621.47\n"))
    assert setup.hardware()[0] is accepted


def test_staged_install_and_repeat(tmp_path, monkeypatch):
    root = tmp_path / "qwen3_runtime"
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.setattr(setup, "RUNTIME", root)
    monkeypatch.setattr(setup, "hardware", lambda: (True, "test GPU"))
    monkeypatch.setattr(setup, "download", lambda url, output, digest: output.touch())
    def extract(archive, dest):
        dest.mkdir(parents=True)
        (dest / ("llama-server.exe" if dest.name == "runtime" else "cudart.dll")).touch()
    monkeypatch.setattr(setup, "extract", extract)
    monkeypatch.setattr(setup, "probe", lambda server, cuda: (server.is_file() and (cuda / "cudart.dll").is_file(), "probe"))
    assert setup.setup()[0]
    assert (root / "runtime" / "llama-server.exe").is_file()
    monkeypatch.setattr(setup, "download", lambda *args: pytest.fail("unexpected repeated download"))
    assert setup.setup()[0]

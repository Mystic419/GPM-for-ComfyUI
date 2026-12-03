import importlib
import os
from pathlib import Path
import subprocess
import sys
import types
import struct
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "gpm_qwen3_testpkg"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT)]
    sys.modules[PACKAGE] = package

discovery = importlib.import_module(PACKAGE + ".gpm_vlm_model_discovery")
qwen3 = importlib.import_module(PACKAGE + ".gpm_vlm_runtime_qwen3")
worker = importlib.import_module(PACKAGE + ".gpm_vlm_internal_worker")


def write_gguf(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    def string(value):
        b = value.encode()
        return struct.pack("<Q", len(b)) + b
    body = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)))
    for key, value in fields.items():
        body.extend(string(key))
        if isinstance(value, str): body.extend(struct.pack("<I", 8) + string(value))
        else: body.extend(struct.pack("<II", 4, value))
    path.write_bytes(body)


@pytest.mark.parametrize("model_name,projector_name", [
    ("huihui-qwen3.5-4b-abliterated.q4_k_m.gguf", "huihui-qwen3.5-4b-abliterated.mmproj-q8_0.gguf"),
    ("huihui-qwen3.5-9b-abliterated.q5_k_m.gguf", "huihui-qwen3.5-9b-abliterated.mmproj-q8_0.gguf"),
])
def test_qwen35_matching_projector_must_be_local_and_unique(tmp_path, model_name, projector_name):
    model = tmp_path / "model" / model_name
    local = model.parent / projector_name
    other = tmp_path / "other" / projector_name
    write_gguf(model, {"general.architecture": "qwen35"})
    assert qwen3.is_supported_model(model)
    assert discovery._auto_pair_mmproj(model, [other, local]) == local
    assert discovery._auto_pair_mmproj(model, [other]) is None


def test_qwen35_rejects_mismatched_projector_before_start(monkeypatch, tmp_path):
    monkeypatch.setenv("GPM_INTERNAL_WORKER_PROCESS", "1")
    name = "other-qwen35.gguf"
    model, projector = tmp_path / name, tmp_path / "wrong.gguf"
    write_gguf(model, {"general.architecture": "qwen35", "qwen35.embedding_length": 2560})
    write_gguf(projector, {"clip.projector_type": "qwen3vl_merger", "clip.vision.projection_dim": 4096})
    runtime = qwen3.GPMQwen3Runtime(name, types.SimpleNamespace(model_path=str(model), mmproj_path=str(projector)))
    ok, error = runtime.start()
    assert not ok and "do not match" in error and runtime.child is None


def test_generic_projector_is_only_paired_from_model_folder(tmp_path):
    model = tmp_path / "model" / qwen3.MODEL_NAME
    local = model.parent / "mmproj-F16.gguf"
    other = tmp_path / "other" / "mmproj-F16.gguf"
    assert discovery._auto_pair_mmproj(model, [other, local]) == local
    assert discovery._auto_pair_mmproj(model, [other]) is None


def test_8b_auto_pairs_only_unambiguous_local_projector(tmp_path):
    model = tmp_path / "8b" / qwen3.MODEL_8B_NAME
    local = model.parent / "8b-mmproj-F16.gguf"
    remote = tmp_path / "4b" / "mmproj-F16.gguf"
    write_gguf(model, {"general.architecture": "qwen3vl"})
    assert qwen3.is_supported_model(model)
    assert discovery._auto_pair_mmproj(model, [remote, local]) == local
    assert discovery._auto_pair_mmproj(model, [remote]) is None
    assert discovery._auto_pair_mmproj(model, [local, model.parent / "mmproj-F16.gguf"]) is None


def test_8b_rejects_4b_projector(tmp_path, monkeypatch):
    monkeypatch.setenv("GPM_INTERNAL_WORKER_PROCESS", "1")
    model = tmp_path / qwen3.MODEL_8B_NAME
    projector = tmp_path / "mmproj-F16.gguf"
    write_gguf(model, {"general.architecture": "qwen3vl", "qwen3vl.embedding_length": 4096})
    write_gguf(projector, {"clip.projector_type": "qwen3vl_merger", "clip.vision.projection_dim": 2560})
    config = types.SimpleNamespace(model_path=str(model), mmproj_path=str(projector))
    runtime = qwen3.GPMQwen3Runtime(model.name, config)
    ok, error = runtime.start()
    assert not ok and "dimensions do not match" in error
    assert runtime.child is None


def test_incorrect_projector_rejected_before_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("GPM_INTERNAL_WORKER_PROCESS", "1")
    model = tmp_path / qwen3.MODEL_NAME
    projector = tmp_path / "mmproj-F16.gguf"
    write_gguf(model, {"general.architecture": "qwen3vl"})
    write_gguf(projector, {"clip.projector_type": "wrong_family"})
    config = types.SimpleNamespace(model_path=str(model), mmproj_path=str(projector))
    runtime = qwen3.GPMQwen3Runtime(model.name, config)
    ok, error = runtime.start()
    assert not ok and "not a compatible" in error
    assert runtime.child is None


def test_other_publishers_and_quantizations_detected_and_paired(tmp_path):
    model = tmp_path / "new" / "custom-name-q5.gguf"
    local = model.parent / "vision.gguf"
    other = tmp_path / "elsewhere" / "vision.gguf"
    write_gguf(model, {"general.architecture": "qwen35", "general.name": "Custom", "qwen35.embedding_length": 4096})
    for projector in (local, other):
        write_gguf(projector, {"clip.projector_type": "qwen3vl_merger", "clip.vision.projection_dim": 4096})
    assert qwen3.model_family(model) == "Qwen3.5"
    assert discovery._auto_pair_mmproj(model, [other, local]) == local
    assert discovery._auto_pair_mmproj(model, [other]) is None
    write_gguf(local, {"general.name": "Different Model", "clip.projector_type": "qwen3vl_merger", "clip.vision.projection_dim": 4096})
    assert discovery._auto_pair_mmproj(model, [local]) is None
    write_gguf(local, {"general.name": "Custom", "clip.projector_type": "qwen3vl_merger", "clip.vision.projection_dim": 4096})
    assert discovery._auto_pair_mmproj(model, [local]) == local
    extra = model.parent / "other-vision.gguf"
    write_gguf(extra, {"clip.projector_type": "qwen3vl_merger", "clip.vision.projection_dim": 4096})
    assert discovery._auto_pair_mmproj(model, [local, extra]) == local
    write_gguf(extra, {"general.name": "Custom", "clip.projector_type": "qwen3vl_merger", "clip.vision.projection_dim": 4096})
    assert discovery._auto_pair_mmproj(model, [local, extra]) is None


def test_text_only_qwen3_and_corrupt_files_are_not_selected(tmp_path):
    text_model = tmp_path / "qwen3-vl-name.gguf"
    write_gguf(text_model, {"general.architecture": "qwen3"})
    assert not qwen3.is_supported_model(text_model)
    text_model.write_bytes(b"GGUF")
    assert not qwen3.is_supported_model(text_model)


def test_qwen3_refuses_to_run_in_host_process(monkeypatch):
    monkeypatch.delenv("GPM_INTERNAL_WORKER_PROCESS", raising=False)
    runtime = qwen3.GPMQwen3Runtime("model", types.SimpleNamespace())
    ok, error = runtime.start()
    assert not ok and "dedicated scanner subprocess" in error


def test_parent_watchdog_recognizes_a_live_and_exited_process():
    assert worker._parent_process_is_alive(os.getpid())
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait(timeout=10)
    assert not worker._parent_process_is_alive(process.pid)

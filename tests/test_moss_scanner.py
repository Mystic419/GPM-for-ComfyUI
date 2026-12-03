import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "gpm_moss_scanner_testpkg"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT)]
    sys.modules[PACKAGE] = package


def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + "." + name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_analyzer_rejects_missing_image():
    node = load("gpm_moss_scanner_node").GPMMOSSImageAnalyzer()
    with pytest.raises(ValueError, match="existing image"):
        node.run("missing-image.png", "model", "(auto)", 1024, 1024)


def test_analyzer_rejects_invalid_canvas(tmp_path):
    node = load("gpm_moss_scanner_node").GPMMOSSImageAnalyzer()
    image = tmp_path / "image.png"
    image.write_bytes(b"test")
    with pytest.raises(ValueError, match="multiples of 16"):
        node.run(str(image), "model", "(auto)", 1000, 1024)


def test_cancellation_stops_worker(tmp_path, monkeypatch):
    module = load("gpm_moss_scanner_node")
    image = tmp_path / "image.png"
    image.write_bytes(b"test")
    model = tmp_path / "Huihui-Qwen3-VL-8B-Instruct-abliterated-Q4_K_M.gguf"
    projector = tmp_path / "mmproj.gguf"
    monkeypatch.setattr(module, "resolve_model_and_mmproj_paths", lambda *_: (model, projector, ""))
    monkeypatch.setattr(module, "is_supported_model", lambda _: True)
    calls = []

    class Process:
        def poll(self): return None
        def kill(self): calls.append("kill")
        def wait(self, timeout=None): calls.append("wait")

    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(module, "_raise_if_execution_interrupted", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        module.GPMMOSSImageAnalyzer().run(str(image), str(model), "(auto)", 1024, 1024)
    assert calls == ["kill", "wait"]


def test_folder_scan_cancellation_stops_worker(tmp_path, monkeypatch):
    module = load("gpm_moss_scanner_node")
    model = tmp_path / "Huihui-Qwen3-VL-8B-Instruct-abliterated-Q4_K_M.gguf"
    monkeypatch.setattr(module, "resolve_model_and_mmproj_paths", lambda *_: (model, tmp_path / "mmproj", ""))
    monkeypatch.setattr(module, "is_supported_model", lambda _: True)
    calls = []

    class Process:
        def poll(self): return None
        def kill(self): calls.append("kill")
        def wait(self, timeout=None): calls.append("wait")

    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(module, "_raise_if_execution_interrupted", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        module.GPMMOSSFolderScanner().scan(str(tmp_path), "SKIP_EXISTING", 0, str(model), "(auto)")
    assert calls == ["kill", "wait"]


def test_moss_preset_can_be_cloned_selected_and_kept_separate(tmp_path, monkeypatch):
    module = load("gpm_moss_scanner_node")
    presets = sys.modules[PACKAGE + ".gpm_vlm_prompt_presets"]
    monkeypatch.setenv("GPM_USER_DATA_DIR", str(tmp_path))
    saved = presets.clone_preset("builtin-moss", "My MOSS")
    saved["system_prompt"] = "My custom grounding instructions"
    saved["use_ban_list"] = True
    saved["ban_list"] = ["unwanted term"]
    presets.save_user_preset(saved)
    assert "My MOSS" in module._moss_preset_choices()
    selected = module._moss_preset_prompt("My MOSS")
    assert "My custom grounding instructions" in selected and "unwanted term" in selected
    with pytest.raises(ValueError, match="not found"):
        module._moss_preset_prompt("SDXL")
    with pytest.raises(ValueError, match="not found"):
        module._moss_preset_prompt("deleted preset")


def test_folder_scanner_size_selector_has_backwards_compatible_default(monkeypatch):
    import inspect
    module = load("gpm_moss_scanner_node")
    monkeypatch.setattr(module, "_moss_model_choices", lambda: ["model"])
    definition = module.GPMMOSSFolderScanner.INPUT_TYPES()["required"]
    assert list(definition)[-1] == "max_image_size"
    assert definition["max_image_size"] == (["768px", "1024px", "1536px", "2048px", "Original"], {"default": "1024px"})
    assert inspect.signature(module.GPMMOSSFolderScanner.scan).parameters["max_image_size"].default == "1024px"

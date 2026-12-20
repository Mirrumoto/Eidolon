import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from pipeline_installer import system_integration as si
from pipeline_installer.commands import parse_vulkan_devices, pick_by_name
from pipeline_installer.config import CONFIG_NAME, GpuChoice, InstallConfig, LlmConfig
from pipeline_installer.manifest import Manifest
from pipeline_installer.paths import assets_path
from pipeline_installer.runtime import orchestrator as orch
from pipeline_installer.runtime.llm import LlmClient, LlmError, parse_spec
from pipeline_installer.runtime.prompts import (
    BASELINE_NEGATIVE, EXAMPLE_SPEC, CharacterSpec, build_prompts, clean_positive, example_prompts,
)
from pipeline_installer.updates import diff_manifests
from pipeline_installer.validate import check_canvas, validate_workflow

WORKFLOWS = {"chroma": "chroma.json", "zimage": "zimage.json", "sdxl": "sdxl.json"}


@pytest.fixture(scope="module")
def manifest():
    return Manifest.load()


def load_wf(name):
    return json.loads(assets_path("workflows", name).read_text(encoding="utf-8"))


# -- prompts ------------------------------------------------------------------
def test_prompts_follow_agents_rules():
    pos, neg = example_prompts("t5")
    assert pos.startswith("character turnaround sheet containing exactly three full-body figures")
    assert pos.endswith("strictly three figures total, nothing else in frame")
    assert '"' not in pos and '"' not in neg
    assert neg == BASELINE_NEGATIVE
    assert "tied up in a tight high bun or ponytail" in pos


def test_clean_positive_strips_negation_and_buzzwords():
    out = clean_positive('a "lifelike" soldier, no helmet, glossy grey bodysuit, wearing boots')
    assert "no helmet" not in out and "lifelike" not in out and "grey" not in out and "bodysuit" not in out
    assert '"' not in out and "boots" in out


def test_prompt_uses_workflow_canvas():
    spec = CharacterSpec.from_dict(EXAMPLE_SPEC)
    assert "across the 1536x1024 frame" in build_prompts(spec, "t5", (1536, 1024))[0]
    assert "across the 1152x768 frame" in build_prompts(spec, "t5", (1152, 768))[0]
    assert orch.workflow_canvas(load_wf("chroma.json")) == (1536, 1024)
    assert orch.workflow_canvas(load_wf("sdxl.json")) == (1152, 768)


def test_canvas_mismatch_is_caught():
    wf = load_wf("sdxl.json")
    assert check_canvas(wf) == []
    wf["27:17"]["inputs"]["width"] = 1536
    assert "canvas mismatch" in check_canvas(wf)[0]


def test_sdxl_has_own_native_canvas():
    wf = load_wf("sdxl.json")
    assert (wf["24"]["inputs"]["width"], wf["24"]["inputs"]["height"]) == (1152, 768)
    assert wf["41"]["inputs"]["image"] == "3view_wireframe_1536x1024.png"  # ControlNet rescales the hint


def test_extra_negative_is_appended():
    _, neg = build_prompts(CharacterSpec("a man", "stocky", "a red shirt", "black", "tattoos, scars"), "t5")
    assert neg.endswith("tattoos, scars")


def test_sdxl_prompt_is_shorter():
    spec = CharacterSpec.from_dict({"description": "a man", "build": "stocky", "outfit": "a red shirt", "hair_color": "black"})
    assert len(build_prompts(spec, "sdxl")[0]) < len(build_prompts(spec, "t5")[0])


# -- LLM client ----------------------------------------------------------------
def test_parse_spec_roundtrip():
    spec = parse_spec('noise {"description":"a woman","build":"slim","outfit":"a red top","hair_color":"black","extra_negative":""} end')
    assert spec.description == "a woman" and spec.hair_color == "black"


@pytest.mark.parametrize("bad", ["", "no json", '{"description": ""}', "{broken"])
def test_parse_spec_rejects_bad(bad):
    with pytest.raises(LlmError):
        parse_spec(bad)


def test_llm_messages_include_previous():
    msgs = LlmClient("http://x").build_messages("make her taller", CharacterSpec("a woman", "slim", "a top", "black"))
    assert [m["role"] for m in msgs] == ["system", "assistant", "user"]
    assert "a woman" in msgs[1]["content"]


# -- commands -------------------------------------------------------------------
def test_vulkan_parse_and_pick():
    text = "Available devices:\n  Vulkan0: AMD Radeon RX 7900 XT (20464 MiB, 18000 MiB free)\n  Vulkan1: AMD Radeon RX 7900 XT (20464 MiB, 19000 MiB free)\n  Vulkan2: AMD Radeon(TM) Graphics (2048 MiB, 2000 MiB free)\n"
    devices = parse_vulkan_devices(text)
    assert devices[0] == (0, "AMD Radeon RX 7900 XT") and len(devices) == 3
    assert pick_by_name(devices, "AMD Radeon RX 7900 XT", 1) == 1
    assert pick_by_name(devices, "NVIDIA GeForce RTX 4090") is None


# -- workflows ------------------------------------------------------------------
@pytest.mark.parametrize("model_id,fname", WORKFLOWS.items())
def test_workflow_patch_prompts_and_seeds(model_id, fname):
    wf = load_wf(fname)
    patched, seeds = orch.patch_workflow(wf, "POS", "NEG", seed=100)
    assert seeds == {"25": 100, "19_7": 101}
    assert patched["25"]["inputs"]["seed"] == 100 and patched["19_7"]["inputs"]["seed"] == 101
    pos_id, neg_id = orch.find_prompt_nodes(patched)
    assert (pos_id, neg_id) == ("22", "23")
    assert patched["22"]["inputs"]["text"] == "POS" and patched["23"]["inputs"]["text"] == "NEG"
    assert wf["22"]["inputs"]["text"] == ""  # input not mutated


def test_random_seeds_differ_per_sampler():
    _, seeds = orch.patch_workflow(load_wf("chroma.json"), "a", "b")
    assert seeds["25"] != seeds["19_7"]


@pytest.mark.parametrize("model_id,fname", WORKFLOWS.items())
def test_workflows_validate(manifest, model_id, fname):
    assert validate_workflow(load_wf(fname), manifest, model_id) == []


def test_workflow_overrides_apply(manifest):
    for model_id, model in manifest.image_models.items():
        for vkey, variant in model["variants"].items():
            wf = load_wf(model["workflow"])
            for ov in variant["overrides"] + model.get("low_vram_overrides", []):
                assert ov["input"] in wf[ov["node"]]["inputs"], (model_id, vkey, ov)


# -- orchestrator against a fake ComfyUI --------------------------------------------
class FakeComfy(BaseHTTPRequestHandler):
    history: dict = {}

    def log_message(self, *a):
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(self.history if self.path.startswith("/history/") else {})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send({"prompt_id": "abc"} if self.path == "/prompt" else {})


@pytest.fixture()
def fake_comfy():
    server = HTTPServer(("127.0.0.1", 0), FakeComfy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_failed_job_is_reported_as_failure(fake_comfy, tmp_path):
    FakeComfy.history = {"abc": {"status": {"status_str": "error", "completed": False, "messages": [
        ["execution_error", {"node_type": "KSampler", "exception_message": "out of memory"}]]}, "outputs": {}}}
    with pytest.raises(orch.PipelineError, match="out of memory"):
        orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", tmp_path, seed=1)


def test_successful_job_returns_glb(fake_comfy, tmp_path):
    FakeComfy.history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {
        "10": {"3d": [{"filename": "m.glb", "subfolder": "3d", "type": "output"}]},
        "28": {"images": [{"filename": "s.png", "subfolder": "", "type": "output"}]},
        "29": {"images": [{"filename": "tmp.png", "subfolder": "", "type": "temp"}]}}}}
    result = orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", tmp_path, seed=5)
    assert result.glb_files == [tmp_path / "3d" / "m.glb"] and result.image_files == [tmp_path / "s.png"]
    assert result.seeds == {"25": 5, "19_7": 6}


def test_success_without_model_file_fails(fake_comfy, tmp_path):
    FakeComfy.history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {}}}
    with pytest.raises(orch.PipelineError, match="3D model"):
        orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", tmp_path)


def test_unreachable_comfy_message(tmp_path):
    with pytest.raises(orch.PipelineError, match="not running"):
        orch.run_pipeline("http://127.0.0.1:9", load_wf("chroma.json"), "p", "n", tmp_path)


# -- config, uninstall safety, updates ---------------------------------------------------
def make_cfg(root: Path, llm: bool = True) -> InstallConfig:
    return InstallConfig(
        install_dir=str(root), app_version="1.0.0", image_model="chroma", variant="uncanny", content="standard",
        prompt_style="t5", gpu=GpuChoice("amd:0", "AMD Radeon RX 7900 XT", "amd", 2, "gfx1100"),
        llm=LlmConfig("small", "Qwen3 4B", "llm/models/q.gguf", "gpu", "AMD", 0) if llm else None,
        manifest_snapshot={"comfyui_commit": "a" * 40, "files": {"uncanny": "x"}, "llama_cpp_tag": "b1"},
    )


def test_config_roundtrip(tmp_path):
    make_cfg(tmp_path).save()
    cfg = InstallConfig.load(tmp_path)
    assert cfg.gpu.device_index == 2 and cfg.llm.size == "small" and cfg.comfy_url.endswith(":8188")


def test_launchers_use_gpu_env(tmp_path):
    cfg = make_cfg(tmp_path)
    files = si.write_launchers(cfg)
    text = (tmp_path / "Start ComfyUI.bat").read_text()
    assert 'set "HIP_VISIBLE_DEVICES=2"' in text and "main.py" in text
    assert any("Language Model" in f.name for f in files)
    assert "GGML_VK_VISIBLE_DEVICES=0" in (tmp_path / "Start Language Model.bat").read_text()


def test_uninstall_refuses_foreign_folder(tmp_path):
    (tmp_path / "important.txt").write_text("x")
    with pytest.raises(si.UnsafeUninstall):
        si.check_safe_to_delete(tmp_path)
    with pytest.raises(si.UnsafeUninstall):
        si.check_safe_to_delete(Path(tmp_path.anchor))


def test_uninstall_keeps_models(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "remove_shortcuts", lambda: None)
    monkeypatch.setattr(si, "unregister_uninstall", lambda: None)
    root = tmp_path / "install"
    make_cfg(root).save()
    (root / "ComfyUI" / "models" / "vae").mkdir(parents=True)
    (root / "ComfyUI" / "models" / "vae" / "ae.safetensors").write_text("m")
    (root / "ComfyUI" / "main.py").write_text("code")
    (root / "env").mkdir()
    si.uninstall(root, keep_models=True)
    assert (root / "ComfyUI" / "models" / "vae" / "ae.safetensors").exists()
    assert not (root / "ComfyUI" / "main.py").exists() and not (root / "env").exists() and not (root / CONFIG_NAME).exists()


def test_uninstall_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "remove_shortcuts", lambda: None)
    monkeypatch.setattr(si, "unregister_uninstall", lambda: None)
    root = tmp_path / "install"
    make_cfg(root).save()
    (root / "ComfyUI" / "models").mkdir(parents=True)
    si.uninstall(root)
    assert not root.exists()


def test_update_diff(tmp_path):
    cfg = make_cfg(tmp_path)
    remote = {"app": {"version": "1.1.0"}, "comfyui": {"commit": "b" * 40}, "llama_cpp": {"tag": "b2"},
              "files": {"uncanny": {"sha256": "y", "dest": "ComfyUI/models/diffusion_models/u.safetensors"}}}
    report = diff_manifests(cfg, remote)
    assert report.available and len(report.changes) == 4
    same = {"app": {"version": "1.0.0"}, "comfyui": {"commit": "a" * 40}, "llama_cpp": {"tag": "b1"}, "files": {"uncanny": {"sha256": "x", "dest": "a/b"}}}
    assert not diff_manifests(cfg, same).available

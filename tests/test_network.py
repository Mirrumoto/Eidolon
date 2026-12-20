"""Opt-in tests that download small real artifacts (uv, ComfyUI source). Run with RUN_NETWORK_TESTS=1."""
import json
import os

import pytest

from pipeline_installer.engine import InstallEngine
from pipeline_installer.hardware import simulated_report
from pipeline_installer.manifest import Manifest
from pipeline_installer.plan import Selection

pytestmark = pytest.mark.skipif(not os.environ.get("RUN_NETWORK_TESTS"), reason="set RUN_NETWORK_TESTS=1")


@pytest.mark.parametrize("model_id,profile", [("chroma", "amd-24"), ("zimage", "nvidia-12"), ("sdxl", "nvidia-16")])
def test_real_steps_without_models_or_torch(tmp_path, model_id, profile):
    manifest = Manifest.load()
    report = simulated_report(profile)
    gpu = report.gpus[0]
    sel = Selection(model_id, "uncensored" if model_id != "chroma" else "standard", "base", gpu.id, None, install_dir=str(tmp_path / "i"))
    engine = InstallEngine(sel, manifest, report, dry_run=False)

    engine._prepare()
    engine._get_uv()
    assert engine.uv.exists()
    engine._comfyui()
    root = tmp_path / "i"
    assert (root / "ComfyUI" / "main.py").exists()
    assert (root / "ComfyUI" / ".pipeline_commit").read_text() == manifest.data["comfyui"]["commit"]
    engine._pipeline_files()

    assert (root / "ComfyUI" / "custom_nodes" / "auto_split_3view" / "__init__.py").exists()
    assert list((root / "ComfyUI" / "input").glob("3view_wireframe_*.png"))
    assert (root / "tools" / "generate_openpose_strip.py").exists()
    wf = json.loads((root / "workflows" / "text_to_3d_api.json").read_text())
    variant = manifest.image_models[model_id]["variants"][sel.variant_key(manifest)]
    for ov in variant["overrides"]:
        assert wf[ov["node"]]["inputs"][ov["input"]] == ov["value"]
    if model_id == "zimage":  # 12 GB card gets the low-VRAM override
        assert wf["21"]["inputs"]["weight_dtype"] == "fp8_e4m3fn"
    if model_id == "chroma":
        assert wf["21"]["inputs"]["unet_name"].startswith("Chroma1-HD")

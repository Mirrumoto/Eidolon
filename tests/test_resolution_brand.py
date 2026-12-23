import json
import threading
from pathlib import Path

import pytest

from pipeline_installer import system_integration as si
from pipeline_installer import vram
from pipeline_installer.config import GpuChoice, InstallConfig, LlmConfig
from pipeline_installer.manifest import Manifest
from pipeline_installer.paths import assets_path
from pipeline_installer.runtime import orchestrator as orch
from pipeline_installer.runtime.llm import LlmError, UNAVAILABLE
from pipeline_installer.runtime.prompts import RESOLUTIONS, CharacterSpec, example_prompts
from pipeline_installer.validate import check_canvas, validate_workflow


@pytest.fixture(scope="module")
def manifest():
    return Manifest.load()


def load_wf(name):
    return json.loads(assets_path("workflows", name).read_text(encoding="utf-8"))


# -- resolution gating -----------------------------------------------------------------
@pytest.mark.parametrize("model_id,variant,total,standard,large", [
    ("chroma", "uncanny", 15.9, True, False),   # the 16 GB card cannot take the large Chroma size
    ("chroma", "uncanny", 24.0, True, True),
    ("chroma", "uncanny", 12.0, True, False),
    ("zimage", "standard", 15.9, True, True),
    ("zimage", "standard", 12.0, True, False),
    ("sdxl", "standard", 24.0, True, False),    # SDXL: large is switched off by the model rule, not by memory
])
def test_resolution_options(manifest, model_id, variant, total, standard, large):
    opts = vram.resolution_options(manifest, model_id, variant, total)
    assert opts["standard"].enabled is standard and opts["large"].enabled is large
    if not large:
        assert opts["large"].note


def test_standard_is_never_switched_off(manifest):
    opts = vram.resolution_options(manifest, "chroma", "uncanny", 8.0)
    assert opts["standard"].enabled and opts["standard"].warn


@pytest.mark.parametrize("variant", ["standard", "uncensored"])
def test_zimage_large_sheet_is_selectable_on_a_20gb_card(manifest, variant):
    """The estimate for the uncensored weights is 0.06 GB over a 20 GB card; that must not switch the size off."""
    large = vram.resolution_options(manifest, "zimage", variant, 19.94)["large"]
    assert large.enabled
    assert vram.best_resolution(vram.resolution_options(manifest, "zimage", variant, 19.94)) == "large"


def test_spill_size_stays_a_warning_and_is_not_the_installer_budget(manifest):
    from pipeline_installer.hardware import GpuInfo, HardwareReport
    from pipeline_installer.plan import Selection

    large = vram.resolution_options(manifest, "zimage", "uncensored", 19.94)["large"]
    assert large.warn and large.spill and "streams" in large.note
    fits = vram.resolution_options(manifest, "zimage", "uncensored", 24.0)["large"]
    assert fits.enabled and not fits.spill
    # The headroom is bounded: a card far below the large-size estimate still cannot take it.
    assert not vram.resolution_options(manifest, "zimage", "uncensored", 12.0)["large"].enabled
    # Other models keep their strict rule (no headroom in the manifest).
    assert not vram.resolution_options(manifest, "chroma", "uncanny", 15.9)["large"].enabled


def test_wireframe_generator_rejects_a_figure_that_would_leave_the_canvas():
    from pipeline_installer.runtime.skeleton import load_generator

    gen = load_generator()
    gen.PoseConfig(height_scale=1.05).validate()  # the documented maximum still fits with the default margin
    with pytest.raises(gen.ConfigError, match="off the top"):
        gen.PoseConfig(height_scale=1.05, ground_margin=60).validate()


def test_sdxl_large_note_explains_why(manifest):
    assert "megapixel" in vram.resolution_options(manifest, "sdxl", "standard", 48.0)["large"].note


def test_best_resolution(manifest):
    assert vram.best_resolution(vram.resolution_options(manifest, "chroma", "uncanny", 24.0)) == "large"
    assert vram.best_resolution(vram.resolution_options(manifest, "chroma", "uncanny", 15.9)) == "standard"


def test_wizard_estimate_uses_best_supported_size(manifest):
    from pipeline_installer.hardware import simulated_report
    from pipeline_installer.plan import Selection

    est16 = vram.estimate_cards(Selection("chroma", "standard", gpu_id="nvidia:0"), simulated_report("nvidia-16"), manifest)[0]
    est24 = vram.estimate_cards(Selection("chroma", "standard", gpu_id="amd:0"), simulated_report("amd-24"), manifest)[0]
    assert est16.image_gb < est24.image_gb  # 16 GB card is estimated at the standard size


# -- applying a size ----------------------------------------------------------------------
@pytest.mark.parametrize("fname,model_id", [("chroma.json", "chroma"), ("zimage.json", "zimage"), ("sdxl.json", "sdxl")])
@pytest.mark.parametrize("key", ["standard", "large"])
def test_apply_resolution_keeps_workflow_valid(manifest, fname, model_id, key):
    w, h = RESOLUTIONS[key]
    wf = orch.apply_resolution(load_wf(fname), (w, h))
    assert (wf["24"]["inputs"]["width"], wf["24"]["inputs"]["height"]) == (w, h)
    assert wf["41"]["inputs"]["image"] == f"3view_wireframe_{w}x{h}.png"
    assert wf["27:13"]["inputs"]["resolution"] == (1024 if w <= 1152 else 1536)
    assert check_canvas(wf) == []
    assert validate_workflow(wf, manifest, model_id) == []


def test_both_wireframes_are_bundled():
    for w, h in RESOLUTIONS.values():
        assert assets_path("input", f"3view_wireframe_{w}x{h}.png").is_file()


def test_apply_resolution_does_not_mutate_input():
    wf = load_wf("chroma.json")
    before = json.dumps(wf)
    orch.apply_resolution(wf, (1152, 768))
    assert json.dumps(wf) == before


# -- rebrand and upgrade from the old name --------------------------------------------------
def test_brand_name():
    assert si.APP_NAME == "Eidolon" and Manifest.load().data["app"]["name"] == "Eidolon"


def make_cfg(root: Path, marker=None):
    cfg = InstallConfig(
        install_dir=str(root), app_version="1.0.0", image_model="chroma", variant="uncanny", content="standard",
        prompt_style="t5", gpu=GpuChoice("amd:0", "AMD Radeon RX 7900 XT", "amd", 0, "gfx1100", 20.0),
        llm=LlmConfig("small", "Qwen3 4B", "llm/models/q.gguf", "gpu", "AMD", 0),
    )
    if marker:
        cfg.marker = marker
    return cfg


def test_old_install_can_still_be_uninstalled(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "remove_shortcuts", lambda: None)
    monkeypatch.setattr(si, "unregister_uninstall", lambda: None)
    root = tmp_path / "old"
    make_cfg(root, marker="3d-character-pipeline").save()
    si.check_safe_to_delete(root)
    si.uninstall(root)
    assert not root.exists()


def test_legacy_artifacts_are_removed(tmp_path, monkeypatch):
    desktop, menu = tmp_path / "Desktop", tmp_path / "Programs"
    desktop.mkdir()
    (menu / "3D Character Pipeline").mkdir(parents=True)
    (desktop / "3D Character Pipeline.lnk").write_text("x")
    (menu / "3D Character Pipeline" / "Uninstall.lnk").write_text("x")
    root = tmp_path / "install"
    root.mkdir()
    (root / "3D Character Pipeline.exe").write_text("x")
    deleted = []
    monkeypatch.setattr(si, "_desktop", lambda: desktop)
    monkeypatch.setattr(si, "_start_menu", lambda name=si.APP_NAME: menu / name)
    monkeypatch.setattr(si, "_delete_key", deleted.append)
    si.remove_legacy_artifacts(root)
    assert not (root / "3D Character Pipeline.exe").exists()
    assert not (desktop / "3D Character Pipeline.lnk").exists() and not (menu / "3D Character Pipeline").exists()
    assert deleted == [si.LEGACY_UNINSTALL_KEY]


def test_config_without_vram_field_still_loads(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg.save()
    data = json.loads((tmp_path / "install.json").read_text())
    del data["gpu"]["vram_total_gb"]
    (tmp_path / "install.json").write_text(json.dumps(data))
    assert InstallConfig.load(tmp_path).gpu.vram_total_gb == 0.0

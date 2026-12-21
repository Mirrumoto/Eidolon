import json

import pytest

from pipeline_installer import switcher
from pipeline_installer.config import GpuChoice, InstallConfig
from pipeline_installer.manifest import Manifest


@pytest.fixture(scope="module")
def manifest():
    return Manifest.load()


@pytest.fixture()
def cfg(tmp_path):
    return InstallConfig(
        install_dir=str(tmp_path), app_version="1.0.0", image_model="chroma", variant="uncanny", content="standard",
        prompt_style="t5", gpu=GpuChoice("nvidia:0", "RTX", "nvidia", 0, None, 24.0),
        manifest_snapshot={"files": {}},
    )


def install(cfg, manifest, model_id, variant):
    for fid in manifest.model_file_ids(model_id, variant):
        path = cfg.root / manifest.file(fid).dest
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


def test_every_variant_is_listed_and_active_one_is_marked(cfg, manifest, fake_downloads):
    install(cfg, manifest, "chroma", "uncanny")
    options = switcher.list_options(cfg, manifest, 24.0)
    keys = [(o.model_id, o.variant_key) for o in options]
    assert keys == [(m, v) for m, model in manifest.image_models.items() for v in model["variants"]]
    active = [o for o in options if o.active]
    assert [(o.model_id, o.variant_key) for o in active] == [("chroma", "uncanny")]
    assert active[0].installed and not next(o for o in options if o.model_id == "sdxl").installed


def test_models_that_do_not_fit_are_disabled(cfg, manifest, fake_downloads, monkeypatch):
    monkeypatch.setitem(manifest.image_models["chroma"], "min_total_vram_gb", 20)
    options = {(o.model_id, o.variant_key): o for o in switcher.list_options(cfg, manifest, 16.0)}
    assert not options[("chroma", "uncanny")].fit.enabled and "20 GB" in options[("chroma", "uncanny")].fit.note
    assert options[("zimage", "standard")].fit.enabled
    assert all(o.fit.enabled for o in switcher.list_options(cfg, manifest, 0.0))  # unknown card: nothing is blocked


def test_switch_downloads_missing_files_and_rewrites_workflow(cfg, manifest, fake_downloads):
    install(cfg, manifest, "chroma", "uncanny")
    seen = []
    switcher.switch_model(cfg, manifest, "sdxl", "uncensored", 24.0, on_progress=lambda f, d: seen.append(f))

    assert set(fake_downloads) == {"lustifySDXLNSFW_endgame.safetensors", "controlnet-openpose-sdxl-1.0.safetensors"}
    assert seen and seen[-1] == pytest.approx(1.0)
    wf = json.loads(cfg.workflow_path.read_text(encoding="utf-8"))
    assert wf["21"]["inputs"]["ckpt_name"] == "lustifySDXLNSFW_endgame.safetensors"

    saved = InstallConfig.load(cfg.root)
    assert (saved.image_model, saved.variant, saved.prompt_style) == ("sdxl", "uncensored", "sdxl")
    assert "sdxl_uncensored" in saved.manifest_snapshot["files"]


def test_switch_to_installed_model_downloads_nothing(cfg, manifest, fake_downloads):
    install(cfg, manifest, "zimage", "standard")
    switcher.switch_model(cfg, manifest, "zimage", "standard", 24.0)
    assert fake_downloads == []
    wf = json.loads(cfg.workflow_path.read_text(encoding="utf-8"))
    assert wf["21"]["inputs"]["unet_name"] == "z_image_turbo_bf16.safetensors"


def test_small_card_gets_low_vram_weights(cfg, manifest, fake_downloads):
    install(cfg, manifest, "zimage", "standard")
    switcher.switch_model(cfg, manifest, "zimage", "standard", 12.0)
    assert json.loads(cfg.workflow_path.read_text(encoding="utf-8"))["21"]["inputs"]["weight_dtype"] == "fp8_e4m3fn"


def test_not_enough_disk_space_leaves_install_untouched(cfg, manifest, fake_downloads, monkeypatch):
    monkeypatch.setattr(switcher, "disk_free_gb", lambda p: 1.0)
    with pytest.raises(switcher.SwitchError, match="disk space"):
        switcher.switch_model(cfg, manifest, "sdxl", "standard", 24.0)
    assert fake_downloads == [] and cfg.image_model == "chroma"
    assert not cfg.workflow_path.exists()


def test_failed_download_keeps_previous_model(cfg, manifest, fake_downloads, monkeypatch):
    from pipeline_installer.downloader import DownloadError

    def boom(*a, **k):
        raise DownloadError("no network")

    monkeypatch.setattr(switcher, "download", boom)
    with pytest.raises(switcher.SwitchError, match="no network"):
        switcher.switch_model(cfg, manifest, "sdxl", "standard", 24.0)
    assert (cfg.image_model, cfg.variant) == ("chroma", "uncanny")
    assert not (cfg.root / "install.json").exists()

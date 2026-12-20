import pytest

from pipeline_installer import vram
from pipeline_installer.hardware import GpuInfo, HardwareReport, simulated_report
from pipeline_installer.compat import LlmPlacement
from pipeline_installer.manifest import Manifest
from pipeline_installer.plan import Selection


@pytest.fixture(scope="module")
def manifest():
    return Manifest.load()


def test_image_peak_in_plausible_ranges(manifest):
    chroma = vram.image_peak(manifest, "chroma", "uncanny", False)
    zimage = vram.image_peak(manifest, "zimage", "standard", False)
    sdxl = vram.image_peak(manifest, "sdxl", "standard", False)
    assert 12 < chroma.peak_gb < 17 and chroma.stage == "drawing the character sheet"
    assert 8 < sdxl.peak_gb < 13
    assert zimage.peak_gb > chroma.peak_gb - 6  # bf16 weights are large


def test_low_vram_halves_zimage_weights(manifest):
    full = vram.image_peak(manifest, "zimage", "standard", False).peak_gb
    low = vram.image_peak(manifest, "zimage", "standard", True).peak_gb
    assert full - low > 4
    # Chroma has no low-VRAM override, so the flag changes nothing.
    assert vram.image_peak(manifest, "chroma", "uncanny", True) == vram.image_peak(manifest, "chroma", "uncanny", False)


def test_bigger_canvas_raises_peak(manifest, monkeypatch):
    base = vram.image_peak(manifest, "chroma", "uncanny", False).peak_gb  # shipped sheet is 1536x1024
    monkeypatch.setattr(vram, "model_canvas", lambda m, mid: (1152, 768))
    smaller = vram.image_peak(manifest, "chroma", "uncanny", False).peak_gb
    # 1536x1024 has 16/9 times the pixels of 1152x768, so activations grow by 3.0 * (16/9 - 1)
    assert base - smaller == pytest.approx(3.0 * (16 / 9 - 1), abs=0.15)


def test_llm_size_includes_cache(manifest):
    small = vram.llm_gb(manifest, "small", "standard")
    medium = vram.llm_gb(manifest, "medium", "standard")
    assert 2.5 < small < 3.5 and 5 < medium < 6.5


def test_current_use_is_taken_from_free_vram(manifest):
    report = simulated_report("amd-24")  # 24 GB total, 22.9 GB free -> 1.1 GB already used
    est = vram.estimate_cards(Selection("sdxl", "standard", gpu_id="amd:0"), report, manifest)[0]
    assert est.other_gb == pytest.approx(1.1, abs=0.01) and est.other_known
    assert est.total_gb == pytest.approx(est.other_gb + est.image_gb)


def test_unknown_free_vram_uses_assumption(manifest):
    gpu = GpuInfo("nvidia:0", "nvidia", "RTX", 16.0, None, "1", 0)
    est = vram.estimate_cards(Selection("sdxl", "standard", gpu_id="nvidia:0"), HardwareReport([gpu], 32.0), manifest)[0]
    assert est.other_gb == manifest.data["vram_model"]["assumed_other_use_gb"] and not est.other_known


def test_status_levels(manifest):
    ok = vram.estimate_cards(Selection("chroma", "standard", gpu_id="amd:0"), simulated_report("amd-24"), manifest)[0]
    over = vram.estimate_cards(Selection("chroma", "standard", gpu_id="nvidia:0"), simulated_report("nvidia-12"), manifest)[0]
    assert ok.status == "ok" and over.status == "over" and over.spare_gb < 0
    tight = vram.CardEstimate(ok.gpu, 6.0, 17.5, 0.0, True)  # 23.5 of 24 GB
    assert tight.status == "tight"


def test_assistant_on_same_card_adds_to_it(manifest):
    report = simulated_report("amd-24")
    sel = Selection("sdxl", "standard", gpu_id="amd:0", llm_size="small", llm_placement=LlmPlacement("gpu", "amd:0"))
    cards = vram.estimate_cards(sel, report, manifest)
    assert len(cards) == 1 and cards[0].llm_gb > 0 and cards[0].image_gb > 0


def test_assistant_on_second_card_gets_own_estimate(manifest):
    report = simulated_report("dual")  # AMD 24 GB (image) + NVIDIA 12 GB (assistant)
    sel = Selection("chroma", "standard", gpu_id="amd:0", llm_size="medium", llm_placement=LlmPlacement("gpu", "nvidia:0"))
    cards = vram.estimate_cards(sel, report, manifest)
    assert [c.gpu.id for c in cards] == ["amd:0", "nvidia:0"]
    assert cards[0].llm_gb == 0 and cards[0].image_gb > 0
    assert cards[1].image_gb == 0 and cards[1].llm_gb > 0
    assert cards[1].other_gb == pytest.approx(1.0, abs=0.01)  # 12 GB total, 11.0 free


def test_no_assistant_means_single_card(manifest):
    cards = vram.estimate_cards(Selection("sdxl", "standard", gpu_id="nvidia:0"), simulated_report("dual"), manifest)
    assert len(cards) == 1


def test_missing_selection_gives_no_estimate(manifest):
    assert vram.estimate_cards(Selection(""), simulated_report("amd-24"), manifest) == []

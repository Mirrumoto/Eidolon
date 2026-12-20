import pytest

from pipeline_installer.compat import (
    default_gpu, evaluate_gpu, llm_availability, model_availability, usable_gpus,
)
from pipeline_installer.hardware import (
    GpuInfo, SIMULATION_PROFILES, gpus_from_dxgi, parse_gpu_usage, parse_nvidia_smi, resolve_gfx, simulated_report,
)
from pipeline_installer.manifest import Manifest
from pipeline_installer.plan import Selection, build_plan


@pytest.fixture(scope="module")
def manifest():
    return Manifest.load()


def test_parse_nvidia_smi():
    out = "0, NVIDIA GeForce RTX 4090, 24564, 22980, 566.03\n1, NVIDIA GeForce RTX 3060, 12288, 11000, 566.03\n"
    gpus = parse_nvidia_smi(out)
    assert [g.id for g in gpus] == ["nvidia:0", "nvidia:1"]
    assert round(gpus[0].total_gb) == 24 and gpus[1].vendor_index == 1
    assert gpus[0].driver == "566.03"


def test_parse_nvidia_smi_ignores_garbage():
    assert parse_nvidia_smi("No devices were found") == []


def test_parse_gpu_usage_sums_per_luid():
    raw = ('[{"Name":"luid_0x00000000_0x00018879_phys_0","DedicatedUsage":4294967296},'
           '{"Name":"luid_0x00000000_0x00018879_phys_1","DedicatedUsage":1073741824},'
           '{"Name":"luid_0x00000000_0x0001B1EE_phys_0","DedicatedUsage":0},{"Name":"junk","DedicatedUsage":5}]')
    usage = parse_gpu_usage(raw)
    assert usage == {0x18879: 5.0, 0x1B1EE: 0.0}
    assert parse_gpu_usage("") == {}


def test_dxgi_amd_mapping_and_integrated(manifest):
    adapters = [
        {"name": "AMD Radeon RX 7900 XT", "vendor_id": 0x1002, "dedicated_gb": 19.9, "free_gb": 15.0},
        {"name": "AMD Radeon(TM) Graphics", "vendor_id": 0x1002, "dedicated_gb": 2.0, "free_gb": 40.0},
        {"name": "NVIDIA GeForce RTX 4090", "vendor_id": 0x10DE, "dedicated_gb": 24.0, "free_gb": 20.0},
    ]
    gpus = gpus_from_dxgi(adapters, manifest.data["amd_name_to_gfx"])
    assert [g.id for g in gpus] == ["amd:0", "amd:1"]  # NVIDIA comes from nvidia-smi instead
    assert gpus[0].gfx == "gfx1100" and not gpus[0].integrated
    assert gpus[1].integrated


@pytest.mark.parametrize("name,gfx", [
    ("AMD Radeon RX 7900 XTX", "gfx1100"), ("AMD Radeon RX 7800 XT", "gfx1101"),
    ("AMD Radeon RX 7600", "gfx1102"), ("AMD Radeon RX 6800 XT", None), ("AMD Radeon RX 9070 XT", None),
])
def test_resolve_gfx(manifest, name, gfx):
    assert resolve_gfx(name, manifest.data["amd_name_to_gfx"]) == gfx


@pytest.mark.parametrize("profile,usable", [
    ("nvidia-12", True), ("nvidia-16", True), ("nvidia-24", True), ("amd-16", True), ("amd-24", True),
    ("dual", True), ("unsupported", False), ("low-free", True), ("small", False), ("none", False),
])
def test_profiles_usability(manifest, profile, usable):
    report = simulated_report(profile)
    assert bool(usable_gpus(report, manifest)) is usable


def test_all_profiles_exist():
    for p in SIMULATION_PROFILES:
        assert simulated_report(p).simulated


def test_low_free_vram_warns(manifest):
    gpu = simulated_report("low-free").gpus[0]
    verdict = evaluate_gpu(gpu, manifest)
    assert verdict.usable and verdict.status == "warn"


def test_old_nvidia_rejected(manifest):
    gpu = GpuInfo("nvidia:0", "nvidia", "NVIDIA TITAN X (Pascal)", 12.0, 11.0, "566.03", 0)
    assert not evaluate_gpu(gpu, manifest).usable


def test_amd_unsupported_generation_rejected(manifest):
    gpu = GpuInfo("amd:0", "amd", "AMD Radeon RX 9070 XT", 16.0, 15.0, None, 0, None)
    verdict = evaluate_gpu(gpu, manifest)
    assert not verdict.usable and "RX 7000" in verdict.reasons[0]


def test_default_gpu_prefers_largest(manifest):
    assert default_gpu(simulated_report("dual"), manifest).total_gb == 24.0


def test_model_availability_tiers(manifest):
    g12 = simulated_report("nvidia-12").gpus[0]
    g24 = simulated_report("nvidia-24").gpus[0]
    a12 = model_availability(g12, manifest)
    a24 = model_availability(g24, manifest)
    assert a12["chroma"].enabled and a12["chroma"].warn
    assert a12["sdxl"].enabled and not a12["sdxl"].warn
    assert a24["chroma"].enabled and not a24["chroma"].warn


def test_llm_placement(manifest):
    # 24 GB card with Chroma (16 GB footprint) has 8 GB spare: both LLM sizes fit on the GPU
    r = simulated_report("nvidia-24")
    a = llm_availability(r, r.gpus[0], "chroma", manifest)
    assert a["small"].placement.kind == "gpu" and a["small"].placement.gpu_id == "nvidia:0"
    assert a["medium"].placement.kind == "gpu"
    # 16 GB card with Chroma has no spare VRAM -> option disabled (no CPU fallback)
    r = simulated_report("nvidia-16")
    assert not llm_availability(r, r.gpus[0], "chroma", manifest)["medium"].enabled
    # 12 GB card has no spare VRAM either
    r = simulated_report("nvidia-12")
    assert not llm_availability(r, r.gpus[0], "sdxl", manifest)["small"].enabled
    # second card is preferred
    r = simulated_report("dual")
    a = llm_availability(r, r.gpus[0], "chroma", manifest)
    assert a["small"].placement.gpu_id == "nvidia:0"


def test_llm_second_card_enables_option(manifest):
    r = simulated_report("dual")
    r.gpus = [g for g in r.gpus]
    a = llm_availability(r, r.gpus[0], "chroma", manifest)
    assert a["medium"].enabled and a["medium"].placement.gpu_id == "nvidia:0"


def test_plan_chroma_uncanny(manifest):
    sel = Selection(image_model="chroma", llm_size="small", content="uncensored")
    plan = build_plan(sel, manifest, "amd")
    ids = [i.id for i in plan.items]
    assert {"uv", "comfyui", "uncanny", "t5xxl", "ae", "chroma_controlnet", "hunyuan3d", "birefnet", "llama_cpp", "llm_small_uncensored"} <= set(ids)
    assert "zimage_uncensored" not in ids
    assert plan.disk_required_gb > plan.download_bytes / 1024**3


def test_plan_content_switch(manifest):
    std = [i.id for i in build_plan(Selection("zimage", "standard"), manifest, "nvidia").items]
    unc = [i.id for i in build_plan(Selection("zimage", "uncensored"), manifest, "nvidia").items]
    assert "zimage_standard" in std and "zimage_uncensored" not in std
    assert "zimage_uncensored" in unc and "zimage_standard" not in unc
    assert "llama_cpp" not in std


def test_every_file_has_hash_and_unique_dest(manifest):
    dests = set()
    for fid in manifest.data["files"]:
        f = manifest.file(fid)
        assert len(f.sha256) == 64 and f.size > 0 and f.url.startswith("https://huggingface.co/")
        assert f.dest not in dests
        dests.add(f.dest)

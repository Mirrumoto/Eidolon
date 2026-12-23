"""Estimate peak video memory for the chosen options.

ComfyUI loads and unloads models between stages, so the pipeline's peak is its heaviest single stage,
not the sum of all models. These are estimates from file sizes plus fixed allowances; they are not measurements.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from .compat import Availability, needs_low_vram, needs_low_vram_overrides
from .hardware import GpuInfo, HardwareReport
from .manifest import Manifest
from .paths import assets_path
from .plan import Selection
from .runtime.orchestrator import workflow_canvas
from .runtime.prompts import DEFAULT_CANVAS, RESOLUTIONS

GIB = 1024**3
TIGHT_MARGIN_GB = 1.0
REFERENCE_CANVAS = (1152, 768)  # activation_gb in the manifest is defined at this sheet size


@dataclass
class ImagePeak:
    peak_gb: float
    stage: str  # which stage sets the peak


@dataclass
class CardEstimate:
    gpu: GpuInfo
    other_gb: float  # already in use by Windows and other programs
    image_gb: float
    llm_gb: float
    other_known: bool
    stage: str = ""

    @property
    def capacity_gb(self) -> float:
        return self.gpu.total_gb

    @property
    def total_gb(self) -> float:
        return self.other_gb + self.image_gb + self.llm_gb

    @property
    def spare_gb(self) -> float:
        return self.capacity_gb - self.total_gb

    @property
    def status(self) -> str:
        if self.spare_gb < 0:
            return "over"
        return "tight" if self.spare_gb < TIGHT_MARGIN_GB else "ok"


def _gb(manifest: Manifest, file_id: str) -> float:
    return manifest.file(file_id).size / GIB


def model_canvas(manifest: Manifest, model_id: str) -> tuple[int, int]:
    path = assets_path("workflows", manifest.image_models[model_id]["workflow"])
    try:
        return workflow_canvas(json.loads(path.read_text(encoding="utf-8")))
    except OSError:
        return DEFAULT_CANVAS


def image_peak(
    manifest: Manifest, model_id: str, variant_key: str, low_vram: bool, canvas: Optional[tuple[int, int]] = None
) -> ImagePeak:
    model = manifest.image_models[model_id]
    vm = manifest.data["vram_model"]
    shared = model["shared_files"]

    main = sum(_gb(manifest, f) for f in model["variants"][variant_key]["files"])
    if low_vram and model.get("low_vram_overrides"):
        main /= 2  # weights are cast from 16-bit to 8-bit on load
    controlnet = sum(_gb(manifest, f) for f in shared if "controlnet" in f)
    text_encoder = sum(_gb(manifest, f) for f in shared if f in ("t5xxl", "qwen3_4b_te"))
    vae = vm["vae_gb"] if "ae" in shared else 0.0

    w, h = canvas or model_canvas(manifest, model_id)
    activations = float(model["activation_gb"]) * (w * h) / (REFERENCE_CANVAS[0] * REFERENCE_CANVAS[1])

    stages = {
        "reading your description": text_encoder + vae,
        "drawing the character sheet": main + controlnet + vae + activations,
        "building the 3D model": _gb(manifest, "hunyuan3d") + vm["decode_3d_gb"],
    }
    stage = max(stages, key=stages.get)
    return ImagePeak(round(stages[stage] + vm["runtime_overhead_gb"], 1), stage)


def llm_gb(manifest: Manifest, size: str, content: str) -> float:
    llm = manifest.llms[size]
    return round(_gb(manifest, llm["variants"][content]["file"]) + float(llm["kv_gb"]), 1)


def resolution_options(manifest: Manifest, model_id: str, variant_key: str, total_gb: float) -> dict[str, Availability]:
    """Which sheet sizes this model and card can use.

    The estimate is built from file sizes, not measured, and ComfyUI streams weights from system memory
    when a stage does not fit, so the large size is only switched off when the estimate is over the
    card by more than the model's ``large_headroom_gb`` (default 0). Inside that headroom it stays
    selectable with a warning. The standard size is never switched off: it is the fallback.
    """
    model = manifest.image_models[model_id]
    headroom = float(model.get("large_headroom_gb", 0.0))
    low = needs_low_vram(total_gb, manifest, model_id)
    options: dict[str, Availability] = {}
    for key, canvas in RESOLUTIONS.items():
        peak = image_peak(manifest, model_id, variant_key, low, canvas).peak_gb
        if key == "large" and model.get("large_supported") is False:
            options[key] = Availability(False, model.get("large_note", "Not recommended for this model."))
        elif key == "large" and peak > total_gb + headroom:
            options[key] = Availability(False, f"Needs about {peak:.0f} GB of video memory; your card has {total_gb:.0f} GB.")
        elif key == "large" and peak > total_gb:
            options[key] = Availability(
                True,
                f"Needs about {peak:.0f} GB, a little over your card's {total_gb:.0f} GB. It still runs, but ComfyUI streams part of the model "
                "from system memory, which is slower. Close other programs first.",
                warn=True, spill=True,
            )
        elif peak > total_gb - 2:  # the standard size is never switched off: it is the fallback
            options[key] = Availability(True, f"Needs about {peak:.0f} GB, close to your card's {total_gb:.0f} GB. Close other programs first.", warn=True)
        else:
            options[key] = Availability(True, f"Needs about {peak:.0f} GB of video memory.")
    return options


def best_resolution(options: dict[str, Availability]) -> str:
    return "large" if options.get("large", Availability(False)).enabled else "standard"


def _other_use(gpu: GpuInfo, manifest: Manifest) -> tuple[float, bool]:
    if gpu.free_gb is None:
        return float(manifest.data["vram_model"]["assumed_other_use_gb"]), False
    return max(0.0, gpu.total_gb - gpu.free_gb), True


def estimate_cards(sel: Selection, report: HardwareReport, manifest: Manifest) -> list[CardEstimate]:
    """One estimate for the image card, plus a second when the assistant runs on a different card."""
    image_gpu: Optional[GpuInfo] = report.by_id(sel.gpu_id)
    if image_gpu is None or not sel.image_model:
        return []

    variant_key = sel.variant_key(manifest)
    options = resolution_options(manifest, sel.image_model, variant_key, image_gpu.total_gb)
    best = best_resolution(options)
    if options[best].spill:  # the installer budgets for a size that fits; the spill size stays a user choice
        best = "standard"
    peak_info = image_peak(
        manifest, sel.image_model, variant_key, needs_low_vram_overrides(image_gpu, manifest, sel.image_model), RESOLUTIONS[best]
    )
    peak = peak_info.peak_gb
    llm = llm_gb(manifest, sel.llm_size, sel.content) if sel.llm_size else 0.0
    llm_card = report.by_id(sel.llm_placement.gpu_id) if sel.llm_size and sel.llm_placement.gpu_id else None

    other, known = _other_use(image_gpu, manifest)
    cards = [CardEstimate(image_gpu, other, peak, llm if llm_card and llm_card.id == image_gpu.id else 0.0, known, peak_info.stage)]
    if llm_card is not None and llm_card.id != image_gpu.id:
        other2, known2 = _other_use(llm_card, manifest)
        cards.append(CardEstimate(llm_card, other2, 0.0, llm, known2))
    return cards

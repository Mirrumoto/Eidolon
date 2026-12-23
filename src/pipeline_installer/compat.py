"""Decide which GPUs, image models and LLM sizes the detected hardware can run."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .hardware import GpuInfo, HardwareReport
from .manifest import Manifest

# CUDA 13 PyTorch builds dropped Maxwell, Pascal and Volta GPUs.
_LEGACY_NVIDIA = re.compile(r"GTX\s*(7|9|10)\d\d|TITAN\s*(X|V|Xp)\b|Quadro\s*(M|P|GP|GV)\d|Tesla\s*(M|P|V)\d", re.I)


@dataclass
class GpuVerdict:
    usable: bool
    status: str  # ok | warn | fail
    reasons: list[str] = field(default_factory=list)


@dataclass
class Availability:
    enabled: bool
    note: str = ""
    warn: bool = False
    spill: bool = field(default=False, kw_only=True)  # enabled, but the estimated peak is over the card: weights stream from system memory


@dataclass
class LlmPlacement:
    kind: str  # gpu | cpu | none
    gpu_id: Optional[str] = None


@dataclass
class LlmAvailability(Availability):
    placement: LlmPlacement = field(default_factory=lambda: LlmPlacement("none"))


def evaluate_gpu(gpu: GpuInfo, manifest: Manifest) -> GpuVerdict:
    req = manifest.requirements
    min_total = float(req["min_total_vram_gb"])
    warn_free = float(req["warn_free_vram_gb"])
    reasons: list[str] = list(gpu.notes)

    if gpu.integrated:
        return GpuVerdict(False, "fail", reasons + ["Integrated graphics share system memory and are too slow for this pipeline."])
    if gpu.vendor not in ("nvidia", "amd"):
        return GpuVerdict(False, "fail", reasons + ["Only NVIDIA and AMD graphics cards are supported."])

    if gpu.vendor == "nvidia":
        if gpu.driver is None:
            return GpuVerdict(False, "fail", reasons + ["The NVIDIA driver was not found. Install the latest NVIDIA driver and rescan."])
        if _LEGACY_NVIDIA.search(gpu.name):
            return GpuVerdict(False, "fail", reasons + ["This card is too old for the CUDA 13 build of PyTorch. An RTX 20-series card or newer is required."])
    else:
        if gpu.gfx is None or gpu.gfx not in manifest.data["amd_supported_gfx"]:
            return GpuVerdict(False, "fail", reasons + ["Only AMD Radeon RX 7000 series (RDNA 3) cards are supported on Windows."])

    if gpu.total_gb < min_total:
        return GpuVerdict(False, "fail", reasons + [f"{gpu.total_gb:.0f} GB of video memory is below the {min_total:.0f} GB minimum."])

    status = "ok"
    if gpu.free_gb is not None and gpu.free_gb < warn_free:
        status = "warn"
        reasons.append(f"Only {gpu.free_gb:.1f} GB is free right now. Close games, browsers and other GPU programs before generating.")
    return GpuVerdict(True, status, reasons)


def usable_gpus(report: HardwareReport, manifest: Manifest) -> list[GpuInfo]:
    return [g for g in report.gpus if evaluate_gpu(g, manifest).usable]


def default_gpu(report: HardwareReport, manifest: Manifest) -> Optional[GpuInfo]:
    candidates = usable_gpus(report, manifest)
    return max(candidates, key=lambda g: (g.total_gb, g.free_gb or 0), default=None)


def model_fit(total_gb: float, manifest: Manifest, model_id: str) -> Availability:
    model = manifest.image_models[model_id]
    if total_gb < float(model["min_total_vram_gb"]):
        return Availability(False, f"Needs at least {model['min_total_vram_gb']} GB of video memory; your card has {total_gb:.0f} GB.")
    if total_gb < float(model["recommended_vram_gb"]):
        return Availability(True, f"Works on your {total_gb:.0f} GB card but is slower ({model['recommended_vram_gb']} GB or more is recommended).", warn=True)
    return Availability(True)


def model_availability(gpu: GpuInfo, manifest: Manifest) -> dict[str, Availability]:
    return {model_id: model_fit(gpu.total_gb, manifest, model_id) for model_id in manifest.image_models}


def needs_low_vram(total_gb: float, manifest: Manifest, model_id: str) -> bool:
    return total_gb < float(manifest.image_models[model_id]["recommended_vram_gb"]) + 4


def needs_low_vram_overrides(gpu: GpuInfo, manifest: Manifest, model_id: str) -> bool:
    return needs_low_vram(gpu.total_gb, manifest, model_id)


def _llm_capable(gpu: GpuInfo) -> bool:
    return gpu.vendor in ("nvidia", "amd") and not gpu.integrated and gpu.total_gb >= 4


def llm_availability(
    report: HardwareReport, image_gpu: GpuInfo, image_model_id: str, manifest: Manifest
) -> dict[str, LlmAvailability]:
    footprint = float(manifest.image_models[image_model_id]["recommended_vram_gb"])
    result: dict[str, LlmAvailability] = {}
    for size, llm in manifest.llms.items():
        need = float(llm["vram_gb"]) + 1.0

        others = [g for g in report.gpus if g.id != image_gpu.id and _llm_capable(g) and g.total_gb >= need]
        if others:
            best = max(others, key=lambda g: g.total_gb)
            result[size] = LlmAvailability(True, f"Will run on your second card ({best.name}).", False, LlmPlacement("gpu", best.id))
        elif image_gpu.total_gb - footprint >= need:
            result[size] = LlmAvailability(True, "Will share your graphics card with the image model.", False, LlmPlacement("gpu", image_gpu.id))
        else:
            result[size] = LlmAvailability(
                False,
                f"Needs about {need:.0f} GB of spare video memory (a 24 GB card, or a second card).",
                False,
                LlmPlacement("none"),
            )
    return result

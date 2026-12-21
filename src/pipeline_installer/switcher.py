"""Switch an existing install to another image model: download what is missing, rewrite the workflow, save the config."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Callable, Optional

from .compat import Availability, model_fit, needs_low_vram
from .config import InstallConfig
from .downloader import DownloadError, download
from .hardware import disk_free_gb
from .manifest import FileEntry, Manifest
from .paths import assets_path
from .runtime.orchestrator import free_memory

GIB = 1024**3
SWITCH_MARGIN_GB = 2.0  # free space to keep after the downloads
ProgressFn = Callable[[float, str], None]  # overall fraction 0..1, detail


class SwitchError(RuntimeError):
    pass


@dataclass
class ModelOption:
    model_id: str
    variant_key: str
    model_title: str
    tagline: str
    label: str
    fit: Availability
    missing: list[FileEntry]
    active: bool

    @property
    def installed(self) -> bool:
        return not self.missing

    @property
    def download_bytes(self) -> int:
        return sum(f.size for f in self.missing)


def build_workflow(manifest: Manifest, model_id: str, variant_key: str, low_vram: bool) -> dict:
    """The ComfyUI workflow for a model, with its weight files (and 8-bit loading on small cards) filled in."""
    model = manifest.image_models[model_id]
    wf = json.loads(assets_path("workflows", model["workflow"]).read_text(encoding="utf-8"))
    overrides = list(model["variants"][variant_key]["overrides"])
    if low_vram:
        overrides += model.get("low_vram_overrides", [])
    for ov in overrides:
        wf[ov["node"]]["inputs"][ov["input"]] = ov["value"]
    return wf


def _present(cfg: InstallConfig, entry: FileEntry) -> bool:
    path = cfg.root / entry.dest
    return path.is_file() and (not entry.size or path.stat().st_size == entry.size)


def _missing(cfg: InstallConfig, manifest: Manifest, model_id: str, variant_key: str) -> list[FileEntry]:
    files = (manifest.file(fid) for fid in manifest.model_file_ids(model_id, variant_key))
    return [f for f in files if not _present(cfg, f)]


def list_options(cfg: InstallConfig, manifest: Manifest, total_gb: float) -> list[ModelOption]:
    """Every image model and variant, with whether it is installed, in use, and fits the graphics card."""
    options: list[ModelOption] = []
    for model_id, model in manifest.image_models.items():
        if total_gb > 0:
            fit = model_fit(total_gb, manifest, model_id)
        else:
            fit = Availability(True, "Your video memory could not be read, so this is not checked.")
        for variant_key, variant in model["variants"].items():
            options.append(ModelOption(
                model_id, variant_key, model["title"], model["tagline"], variant["label"], fit,
                _missing(cfg, manifest, model_id, variant_key),
                cfg.image_model == model_id and cfg.variant == variant_key,
            ))
    return options


def switch_model(
    cfg: InstallConfig,
    manifest: Manifest,
    model_id: str,
    variant_key: str,
    total_gb: float,
    token: str = "",
    on_progress: Optional[ProgressFn] = None,
    cancel: Optional[threading.Event] = None,
) -> None:
    """Make `model_id` / `variant_key` the active model. On failure the previous model stays active."""
    model = manifest.image_models[model_id]
    missing = _missing(cfg, manifest, model_id, variant_key)
    total = sum(f.size for f in missing)
    if missing:
        free = disk_free_gb(cfg.root)
        if free < total / GIB + SWITCH_MARGIN_GB:
            raise SwitchError(f"Not enough disk space: about {total / GIB + SWITCH_MARGIN_GB:.0f} GB needed, {free:.0f} GB free.")

    finished = 0
    for entry in missing:
        name = entry.dest.rsplit("/", 1)[-1]

        def progress(done: int, _size: int, name: str = name, base: int = finished) -> None:
            if on_progress:
                on_progress((base + done) / max(1, total), f"{name}  {(base + done) / GIB:.2f} / {total / GIB:.2f} GB")

        try:
            download(entry.url, cfg.root / entry.dest, entry.size, entry.sha256, token, progress, cancel)
        except DownloadError as exc:
            raise SwitchError(str(exc)) from exc
        finished += entry.size

    wf = build_workflow(manifest, model_id, variant_key, needs_low_vram(total_gb, manifest, model_id))
    cfg.workflow_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg.workflow_path.with_name(cfg.workflow_path.name + ".tmp")
    tmp.write_text(json.dumps(wf, indent=2), encoding="utf-8")
    tmp.replace(cfg.workflow_path)

    cfg.image_model, cfg.variant, cfg.prompt_style = model_id, variant_key, model["prompt_style"]
    cfg.manifest_snapshot.setdefault("files", {}).update(
        {fid: manifest.data["files"][fid]["sha256"] for fid in manifest.model_file_ids(model_id, variant_key)}
    )
    cfg.save()
    free_memory(cfg.comfy_url)  # let ComfyUI drop the previous model's weights

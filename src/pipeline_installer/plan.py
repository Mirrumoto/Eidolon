"""Turn the user's selections into a concrete list of downloads and a disk-space estimate."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .compat import LlmPlacement
from .manifest import Manifest

ENV_ESTIMATE_GB = {"amd": 8.0, "nvidia": 7.0}  # Python environment: PyTorch plus vendor runtime libraries
EXTRACTED_ARCHIVES_GB = 1.0


@dataclass
class Selection:
    image_model: str
    content: str = "standard"  # standard | uncensored
    chroma_style: str = "uncanny"
    gpu_id: str = ""
    llm_size: Optional[str] = None
    llm_placement: LlmPlacement = field(default_factory=lambda: LlmPlacement("none"))
    install_dir: str = r"C:\Eidolon"
    hf_token: str = ""
    accepted_licenses: list[str] = field(default_factory=list)

    def variant_key(self, manifest: Manifest) -> str:
        return manifest.variant_key(self.image_model, self.content, self.chroma_style)


@dataclass
class DownloadItem:
    id: str
    label: str
    url: str
    size: int
    sha256: str
    dest: str  # relative to the install root
    needs_token: bool = False


@dataclass
class InstallPlan:
    items: list[DownloadItem]
    vendor: str
    download_bytes: int
    disk_required_gb: float


def build_plan(sel: Selection, manifest: Manifest, vendor: str) -> InstallPlan:
    items: list[DownloadItem] = []

    uv = manifest.data["uv"]
    items.append(DownloadItem("uv", "Python tooling (uv)", uv["url"], uv["size"], uv["sha256"], "_downloads/uv.zip"))
    comfy = manifest.data["comfyui"]
    items.append(DownloadItem("comfyui", f"ComfyUI {comfy['version']}", comfy["url"], 0, "", "_downloads/comfyui.zip"))

    for fid in manifest.model_file_ids(sel.image_model, sel.variant_key(manifest)):
        f = manifest.file(fid)
        items.append(DownloadItem(fid, f.dest.rsplit("/", 1)[-1], f.url, f.size, f.sha256, f.dest))

    if sel.llm_size:
        llama = manifest.data["llama_cpp"]
        items.append(DownloadItem("llama_cpp", "LLM runtime (llama.cpp)", llama["url"], llama["size"], llama["sha256"], "_downloads/llama_cpp.zip"))
        f = manifest.file(manifest.llm_file_id(sel.llm_size, sel.content))
        items.append(DownloadItem(f.id, f.dest.rsplit("/", 1)[-1], f.url, f.size, f.sha256, f.dest))

    download_bytes = sum(i.size for i in items)
    disk_gb = download_bytes / 1024**3 + ENV_ESTIMATE_GB[vendor] + EXTRACTED_ARCHIVES_GB + float(manifest.requirements["disk_margin_gb"])
    return InstallPlan(items, vendor, download_bytes, round(disk_gb, 1))

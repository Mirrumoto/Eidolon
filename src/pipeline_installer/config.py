"""Install configuration written at install time and read by the desktop app and launchers."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

CONFIG_NAME = "install.json"
MARKER = "eidolon"
LEGACY_MARKERS = ("3d-character-pipeline",)  # installs made before the rename


@dataclass
class GpuChoice:
    id: str
    name: str
    vendor: str  # nvidia | amd
    device_index: int  # value for CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES
    gfx: Optional[str] = None
    vram_total_gb: float = 0.0  # 0 means unknown (older installs)


@dataclass
class LlmConfig:
    size: str
    label: str
    model_file: str  # relative to install root
    placement: str  # gpu | cpu
    gpu_name: Optional[str] = None
    vulkan_device: Optional[int] = None
    port: int = 8080


@dataclass
class InstallConfig:
    install_dir: str
    app_version: str
    image_model: str
    variant: str
    content: str
    prompt_style: str
    gpu: GpuChoice
    llm: Optional[LlmConfig] = None
    comfy_port: int = 8188
    reserve_vram_gb: float = 2.0
    blender_path: Optional[str] = None  # explicit blender.exe for the head/body merge; auto-detected when unset
    manifest_snapshot: dict[str, Any] = field(default_factory=dict)
    proportions: dict[str, Any] = field(default_factory=dict)  # last-used Proportions & Skeleton settings from the app
    marker: str = MARKER

    # -- paths ------------------------------------------------------------
    @property
    def root(self) -> Path:
        return Path(self.install_dir)

    @property
    def env_python(self) -> Path:
        return self.root / "env" / "Scripts" / "python.exe"

    @property
    def comfy_dir(self) -> Path:
        return self.root / "ComfyUI"

    @property
    def workflow_path(self) -> Path:
        return self.root / "workflows" / "text_to_3d_api.json"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def llama_server(self) -> Path:
        return self.root / "llm" / "bin" / "llama-server.exe"

    @property
    def comfy_url(self) -> str:
        return f"http://127.0.0.1:{self.comfy_port}"

    @property
    def llm_url(self) -> Optional[str]:
        return f"http://127.0.0.1:{self.llm.port}" if self.llm else None

    # -- persistence ------------------------------------------------------
    def save(self) -> Path:
        path = self.root / CONFIG_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, install_dir: Path) -> "InstallConfig":
        data = json.loads((Path(install_dir) / CONFIG_NAME).read_text(encoding="utf-8"))
        data["gpu"] = GpuChoice(**data["gpu"])
        if data.get("llm"):
            data["llm"] = LlmConfig(**data["llm"])
        return cls(**data)


def find_install_dir_from_exe(exe_dir: Path) -> Optional[Path]:
    """The desktop app lives in the install folder, so look next to it."""
    for candidate in (exe_dir, exe_dir.parent):
        if (candidate / CONFIG_NAME).is_file():
            return candidate
    return None

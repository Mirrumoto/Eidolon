"""Command lines and environments for ComfyUI and llama-server, shared by launchers and the desktop app."""
from __future__ import annotations

import re
from typing import Optional

from .config import InstallConfig


def gpu_env(cfg: InstallConfig) -> dict[str, str]:
    idx = str(cfg.gpu.device_index)
    if cfg.gpu.vendor == "nvidia":
        return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": idx}
    return {"HIP_VISIBLE_DEVICES": idx}


def comfy_command(cfg: InstallConfig) -> list[str]:
    return [
        str(cfg.env_python), "main.py",
        "--listen", "127.0.0.1", "--port", str(cfg.comfy_port),
        "--reserve-vram", f"{cfg.reserve_vram_gb:g}",
        "--disable-auto-launch",
    ]


def llm_command(cfg: InstallConfig) -> list[str]:
    assert cfg.llm is not None
    cmd = [
        str(cfg.llama_server), "-m", str(cfg.root / cfg.llm.model_file),
        "--host", "127.0.0.1", "--port", str(cfg.llm.port),
        "--ctx-size", "4096", "--parallel", "1",
        "--flash-attn", "on", "--jinja", "--reasoning-budget", "0",
    ]
    if cfg.llm.placement == "cpu":
        cmd += ["--device", "none", "--n-gpu-layers", "0"]
    else:
        cmd += ["--n-gpu-layers", "999", "--split-mode", "none"]
    return cmd


def llm_env(cfg: InstallConfig) -> dict[str, str]:
    assert cfg.llm is not None
    if cfg.llm.placement == "gpu" and cfg.llm.vulkan_device is not None:
        return {"GGML_VK_VISIBLE_DEVICES": str(cfg.llm.vulkan_device)}
    return {}


_VK_LINE = re.compile(r"Vulkan(\d+):\s*(.+?)\s*\(")


def parse_vulkan_devices(text: str) -> list[tuple[int, str]]:
    return [(int(m.group(1)), m.group(2)) for m in _VK_LINE.finditer(text)]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("(tm)", "").replace("(r)", ""))


def pick_by_name(devices: list[tuple[int, str]], gpu_name: str, ordinal: int = 0) -> Optional[int]:
    """Pick the device whose name matches; `ordinal` disambiguates identical cards."""
    target = _norm(gpu_name)
    matches = [idx for idx, name in devices if target in _norm(name) or _norm(name) in target]
    if not matches:
        return None
    return matches[min(ordinal, len(matches) - 1)]

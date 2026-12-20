"""Locate bundled resources both in development and inside the PyInstaller bundle."""
from __future__ import annotations

import sys
from pathlib import Path


def resource_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


def data_path(*parts: str) -> Path:
    return resource_root().joinpath("data", *parts)


def assets_path(*parts: str) -> Path:
    return resource_root().joinpath("assets", *parts)


def app_command() -> list[str]:
    """Command line that starts this program (frozen exe or `python -m`)."""
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, "-m", "pipeline_installer"]

"""Typed access to data/manifest.json."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .paths import data_path


@dataclass(frozen=True)
class FileEntry:
    id: str
    url: str
    size: int
    sha256: str
    dest: str  # relative to the install root, forward slashes
    license: str = ""


class Manifest:
    def __init__(self, data: dict[str, Any]):
        self.data = data

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Manifest":
        p = path or data_path("manifest.json")
        return cls(json.loads(p.read_text(encoding="utf-8")))

    # -- simple accessors -------------------------------------------------
    @property
    def requirements(self) -> dict[str, Any]:
        return self.data["requirements"]

    @property
    def image_models(self) -> dict[str, Any]:
        return self.data["image_models"]

    @property
    def llms(self) -> dict[str, Any]:
        return self.data["llms"]

    @property
    def licenses(self) -> list[dict[str, Any]]:
        return self.data["licenses"]

    def file(self, file_id: str) -> FileEntry:
        f = self.data["files"][file_id]
        return FileEntry(file_id, f["url"], int(f["size"]), f.get("sha256", ""), f["dest"], f.get("license", ""))

    # -- selection helpers ------------------------------------------------
    def variant_key(self, model_id: str, content: str, style: Optional[str] = None) -> str:
        model = self.image_models[model_id]
        if model["variant_by"] == "choice":
            key = style or model["default_variant"]
        else:
            key = content
        if key not in model["variants"]:
            raise KeyError(f"{model_id} has no variant {key!r}")
        return key

    def model_file_ids(self, model_id: str, variant_key: str) -> list[str]:
        model = self.image_models[model_id]
        ids = list(self.data["common_files"]) + list(model["shared_files"]) + list(model["variants"][variant_key]["files"])
        seen: list[str] = []
        for i in ids:
            if i not in seen:
                seen.append(i)
        return seen

    def llm_file_id(self, size: str, content: str) -> str:
        return self.llms[size]["variants"][content]["file"]

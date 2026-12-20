"""Compare the installed versions with a published manifest."""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Optional

from .config import InstallConfig


@dataclass
class UpdateReport:
    available: bool
    changes: list[str]


def diff_manifests(cfg: InstallConfig, remote: dict) -> UpdateReport:
    snap = cfg.manifest_snapshot
    changes: list[str] = []
    if remote.get("app", {}).get("version") and remote["app"]["version"] != cfg.app_version:
        changes.append(f"App {cfg.app_version} -> {remote['app']['version']}")
    commit = remote.get("comfyui", {}).get("commit")
    if commit and commit != snap.get("comfyui_commit"):
        changes.append(f"ComfyUI {str(snap.get('comfyui_commit', '?'))[:8]} -> {commit[:8]}")
    llama = remote.get("llama_cpp", {}).get("tag")
    if snap.get("llama_cpp_tag") and llama and llama != snap["llama_cpp_tag"]:
        changes.append(f"LLM runtime {snap['llama_cpp_tag']} -> {llama}")
    for fid, sha in snap.get("files", {}).items():
        new = remote.get("files", {}).get(fid, {}).get("sha256")
        if new and new != sha:
            changes.append(f"Model file updated: {remote['files'][fid]['dest'].rsplit('/', 1)[-1]}")
    return UpdateReport(bool(changes), changes)


def check_for_updates(cfg: InstallConfig, update_url: Optional[str]) -> Optional[UpdateReport]:
    """Returns None when no update channel is configured."""
    if not update_url:
        return None
    with urllib.request.urlopen(update_url, timeout=20) as resp:
        remote = json.loads(resp.read().decode("utf-8"))
    return diff_manifests(cfg, remote)

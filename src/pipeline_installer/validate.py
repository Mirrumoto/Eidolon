"""Static checks for the bundled workflow JSON files (no ComfyUI process, no models)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from .manifest import Manifest
from .paths import assets_path

REQUIRED_NODES = ("10", "21", "22", "23", "25", "19_7", "41")
# The standalone head workflow has no 2D stage: SaveGLB, a head-crop LoadImage and the 3D sampler.
HEAD_REQUIRED_NODES = ("10", "41", "19_7")
# loader input name -> files must come from the manifest
FILE_KEYS = {"unet_name", "ckpt_name", "clip_name", "vae_name", "control_net_name", "name", "bg_removal_name"}
WIREFRAME_NAME = re.compile(r"3view_wireframe_(\d+)x(\d+)\.png")


def is_link(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)


def check_structure(wf: dict[str, Any], required: tuple[str, ...] = REQUIRED_NODES) -> list[str]:
    errors: list[str] = []
    for nid in required:
        if nid not in wf:
            errors.append(f"missing required node {nid}")
    for nid, node in wf.items():
        if "class_type" not in node or "inputs" not in node:
            errors.append(f"node {nid}: needs class_type and inputs")
            continue
        for key, value in node["inputs"].items():
            if is_link(value) and value[0] not in wf:
                errors.append(f"node {nid}.{key}: links to missing node {value[0]}")
    return errors


def find_cycles(wf: dict[str, Any]) -> list[str]:
    state: dict[str, int] = {}
    errors: list[str] = []

    def visit(nid: str, path: list[str]) -> None:
        if state.get(nid) == 2 or nid not in wf:
            return
        if state.get(nid) == 1:
            errors.append("cycle: " + " -> ".join(path + [nid]))
            return
        state[nid] = 1
        for v in wf[nid].get("inputs", {}).values():
            if is_link(v):
                visit(v[0], path + [nid])
        state[nid] = 2

    for nid in wf:
        visit(nid, [])
    return errors


def expected_file_names(manifest: Manifest, model_id: str) -> set[str]:
    model = manifest.image_models[model_id]
    names: set[str] = set()
    for variant_key in model["variants"]:
        for fid in manifest.model_file_ids(model_id, variant_key):
            names.add(manifest.file(fid).dest.rsplit("/", 1)[-1])
    return names


def check_filenames(wf: dict[str, Any], manifest: Manifest, model_id: str) -> list[str]:
    allowed = expected_file_names(manifest, model_id)
    errors: list[str] = []
    for nid, node in wf.items():
        for key, value in node.get("inputs", {}).items():
            if key in FILE_KEYS and isinstance(value, str) and value not in allowed:
                errors.append(f"node {nid}.{key}={value!r} is not a file the installer downloads for {model_id}")
            if key == "image" and node.get("class_type") == "LoadImage":
                if not isinstance(value, str) or not WIREFRAME_NAME.fullmatch(value):
                    errors.append(f"node {nid}: LoadImage must use a 3view_wireframe_WxH.png file, got {value!r}")
                elif not assets_path("input", value).is_file():
                    errors.append(f"node {nid}: {value} is not bundled in assets/input")
    return errors


def check_canvas(wf: dict[str, Any]) -> list[str]:
    """The sampler canvas (24) and the white background used for the cut-out (27:17) must have the same size."""
    a = wf.get("24", {}).get("inputs", {})
    b = wf.get("27:17", {}).get("inputs", {})
    if (a.get("width"), a.get("height")) != (b.get("width"), b.get("height")):
        return [f"canvas mismatch: node 24 is {a.get('width')}x{a.get('height')} but node 27:17 is {b.get('width')}x{b.get('height')}"]
    return []


def check_variant_overrides(manifest: Manifest, model_id: str) -> list[str]:
    """Each variant's override filenames must match the files that variant downloads."""
    errors: list[str] = []
    model = manifest.image_models[model_id]
    for vkey, variant in model["variants"].items():
        files = {manifest.file(f).dest.rsplit("/", 1)[-1] for f in variant["files"]}
        for ov in variant["overrides"]:
            if isinstance(ov["value"], str) and ov["input"] in FILE_KEYS and ov["value"] not in files:
                errors.append(f"{model_id}/{vkey}: override {ov['value']!r} is not among {sorted(files)}")
    return errors


_NODE_NAME = re.compile(r'node_id\s*=\s*"(\w+)"|^\s*"(\w+)"\s*:\s*\w+[,\s]*$', re.M)


def scan_known_node_classes(comfy_dir: Path, extra_dirs: Iterable[Path] = ()) -> set[str]:
    """Superset of node class names ComfyUI registers, found by reading its source."""
    names: set[str] = set()
    roots = [comfy_dir / "nodes.py", comfy_dir / "comfy_extras", *extra_dirs]
    files: list[Path] = []
    for root in roots:
        files.extend([root] if root.is_file() else sorted(root.rglob("*.py")))
    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore")
        for m in _NODE_NAME.finditer(text):
            names.add(m.group(1) or m.group(2))
    return names


def check_node_classes(wf: dict[str, Any], known: set[str]) -> list[str]:
    return [f"node {nid}: unknown class_type {n['class_type']!r}" for nid, n in wf.items() if n.get("class_type") not in known]


def validate_workflow(wf: dict[str, Any], manifest: Manifest, model_id: str, known_classes: set[str] | None = None) -> list[str]:
    errors = check_structure(wf) + find_cycles(wf) + check_canvas(wf) + check_filenames(wf, manifest, model_id) + check_variant_overrides(manifest, model_id)
    if known_classes is not None:
        errors += check_node_classes(wf, known_classes)
    return errors


def check_head_filenames(wf: dict[str, Any], manifest: Manifest) -> list[str]:
    """The head workflow has no 2D stage; its loader files must come from the manifest's common files."""
    allowed = {manifest.file(fid).dest.rsplit("/", 1)[-1] for fid in manifest.data["common_files"]}
    errors: list[str] = []
    for nid, node in wf.items():
        for key, value in node.get("inputs", {}).items():
            if key in FILE_KEYS and isinstance(value, str) and value not in allowed:
                errors.append(f"node {nid}.{key}={value!r} is not a common file the installer downloads")
    return errors


def validate_head_workflow(wf: dict[str, Any], manifest: Manifest, known_classes: set[str] | None = None) -> list[str]:
    """Static checks for the standalone high-octree head workflow (hunyuan3d_head.json).

    No canvas or wireframe-hint rules apply: the orchestrator points the three LoadImage nodes at
    the head crops produced by the full-body pass, and there is no 2D sampler stage.
    """
    errors = check_structure(wf, HEAD_REQUIRED_NODES) + find_cycles(wf) + check_head_filenames(wf, manifest)
    if known_classes is not None:
        errors += check_node_classes(wf, known_classes)
    return errors

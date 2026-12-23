"""ComfyUI output filename patterns and per-run grouping, shared by the orchestrator and the GUI.

The bundled workflows (chroma / zimage / sdxl, plus the standalone hunyuan3d_head) save through a
fixed set of nodes: SaveImage 28-31 write the turnaround sheet and the front/left/back cut-outs
with the ``ComfyUI`` / ``ComfyUI_front`` / ``ComfyUI_left`` / ``ComfyUI_back`` prefixes, SaveGLB
node 10 writes ``3d/ComfyUI_<counter>_.glb`` (the head pass uses ``3d/ComfyUI_head_...``), and the
merge backend writes ``ComfyUI_merged_<backend>_<counter>_.glb`` next to the body mesh. ComfyUI
appends a zero-padded counter per prefix (``_00001_``), so every file one generation run produces
shares that counter -- the conservative grouping key for the history strip. Files whose name does
not carry a counter are never merged into a group; each stays on its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ComfyUI names saved files "<prefix>_<counter:05>_.png"; the trailing underscore is part of it,
# but both spellings are accepted so a renamed export still groups.
COUNTER_RE = re.compile(r"_(\d{4,})_?\.[A-Za-z0-9]+$")
SHEET_RE = re.compile(r"^ComfyUI_\d+_?\.png$")
CUTOUT_RES = {v: re.compile(rf"^ComfyUI_{v}_\d+_?\.png$") for v in ("front", "left", "back")}
HEAD_CROP_RE = re.compile(r"^.+_head_(?:front|side|back)_\d+_?\.png$")
MERGED_GLB_RE = re.compile(r"^ComfyUI_merged(?:_[A-Za-z0-9]+)?_\d+_?\.glb$")
BODY_GLB_RE = re.compile(r"^ComfyUI_\d+_?\.glb$")
HEAD_GLB_RE = re.compile(r"^ComfyUI_head_\d+_?\.glb$")

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
FILE_SUFFIXES = IMAGE_SUFFIXES + (".glb",)


def classify(path: Path) -> str:
    """One of "sheet", "front"/"left"/"back", "head_crop", "body_glb", "head_glb", "merged_glb", "other"."""
    name = path.name
    if SHEET_RE.match(name):
        return "sheet"
    for view, pattern in CUTOUT_RES.items():
        if pattern.match(name):
            return view
    if HEAD_CROP_RE.match(name):
        return "head_crop"
    if MERGED_GLB_RE.match(name):
        return "merged_glb"
    if BODY_GLB_RE.match(name):
        return "body_glb"
    if HEAD_GLB_RE.match(name):
        return "head_glb"
    return "other"


def counter_of(path: Path) -> Optional[int]:
    """The ComfyUI save counter in a filename, or None when it does not carry one."""
    match = COUNTER_RE.search(path.name)
    return int(match.group(1)) if match else None


@dataclass
class RunGroup:
    """Every output file that shares one ComfyUI save counter (one generation run)."""

    counter: Optional[int]
    files: list[Path] = field(default_factory=list)

    def _pick(self, kinds: tuple[str, ...]) -> Optional[Path]:
        for path in self.files:
            if classify(path) in kinds:
                return path
        return None

    @property
    def sheet(self) -> Optional[Path]:
        return self._pick(("sheet",))

    @property
    def cutouts(self) -> dict[str, Path]:
        found = {}
        for path in self.files:
            kind = classify(path)
            if kind in ("front", "left", "back"):
                found[kind] = path
        return found

    @property
    def glb(self) -> Optional[Path]:
        """The model to show: the merged mesh when there is one, else the body, else the head pass."""
        return self._pick(("merged_glb", "body_glb", "head_glb"))

    @property
    def badges(self) -> list[str]:
        kinds = {classify(path) for path in self.files}
        badges = []
        if kinds & {"sheet", "front", "left", "back", "head_crop"}:
            badges.append("2D")
        if kinds & {"body_glb", "head_glb"}:
            badges.append("3D")
        if "merged_glb" in kinds:
            badges.append("Merged")
        return badges

    def newest_mtime(self) -> float:
        best = 0.0
        for path in self.files:
            try:
                best = max(best, path.stat().st_mtime)
            except OSError:
                continue
        return best

    def label(self) -> str:
        """A short human name for the strip card: the sheet file when there is one, else any output."""
        for kind in ("sheet", "body_glb", "merged_glb"):
            path = self._pick((kind,))
            if path is not None:
                return path.name
        return self.files[0].name if self.files else ""


def _files_under(output_dir: Path) -> list[Path]:
    if not output_dir.is_dir():
        return []
    found = []
    for path in output_dir.rglob("*"):
        try:
            if path.is_file() and path.suffix.lower() in FILE_SUFFIXES:
                found.append(path)
        except OSError:  # a file vanishing mid-scan must not break the strip
            continue
    return found


def new_files_since(output_dir: Path, since: float) -> list[Path]:
    """Files under ``output_dir`` whose mtime is at or after ``since`` (wall clock), oldest first.

    This is how a running job's own outputs are told apart from the previous run's leftovers: only
    files written after the run started (minus a small clock-granularity slack) are reported.
    """
    fresh = []
    for path in _files_under(output_dir):
        try:
            if path.stat().st_mtime >= since:
                fresh.append(path)
        except OSError:
            continue
    fresh.sort(key=lambda p: (p.stat().st_mtime, str(p)))
    return fresh


def scan_runs(output_dir: Path, limit: int = 40) -> list[RunGroup]:
    """Group the newest ``limit`` output files under ``output_dir`` into per-run groups, newest first.

    Conservative: only files sharing an exact ComfyUI counter are merged; uncountered files each
    form their own group. The cap bounds both the directory walk's reporting and the strip's size.
    """
    files = _files_under(output_dir)
    if not files:
        return []
    files.sort(key=_mtime_of, reverse=True)
    files = files[:limit]
    groups: dict[object, RunGroup] = {}
    for path in files:
        counter = counter_of(path)
        key: object = counter if counter is not None else path  # uncountered files never merge
        group = groups.get(key)
        if group is None:
            group = RunGroup(counter=counter)
            groups[key] = group
        group.files.append(path)
    ordered = sorted(groups.values(), key=lambda g: g.newest_mtime(), reverse=True)
    return [g for g in ordered if g.files]


def _mtime_of(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0
"""Graft the high-octree head mesh onto the full-body mesh (Phase 4).

Dual backend, one geometry contract. The ``blender`` backend runs
``scripts/merge_head_body_blender.py`` headless when Blender is installed; the ``python``
backend does the same job in-process with ``trimesh`` + ``manifold3d``. ``--force-python-merge``
(or ``backend="python"``) always picks the pure-Python backend so both can be tested side by side.

Geometry contract (identical in both backends):

0. Every mesh is first reduced to its **largest connected component** (shared-vertex connectivity
   through face edges). Hunyuan3D GLB outputs carry stray marching-cubes fragments -- thousands of
   tiny disconnected shells scattered around the real mesh -- which would otherwise survive the
   neck cuts as sliver shells and pollute the boolean union.
1. The up axis is the body mesh's largest bounding-box extent (the bundled glTF outputs are Y-up).
2. Each mesh is cut at its **own** mid-neck plane -- never at one shared height fraction:
   - The body keeps everything below its neck cut plane. ``--body-cut-height`` gives an explicit
     fraction of the body height from the feet; by default the plane is auto-detected as the
     narrowest horizontal cross-section (the neck pinch) inside the top 20% of the body mesh,
     falling back to ``DEFAULT_BODY_CUT_HEIGHT_FRACTION`` when detection finds nothing. The
     pinch of these meshes sits right under the chin (there is no neck cylinder above it), so the
     auto cut stays on the pinch and is capped below the detected chin onset; an explicit
     ``--body-cut-height`` is taken literally. The collar ledge is not removed by cutting higher
     but by tapering the body neck onto the head ring (step 3).
   - The head is cut at its own mid-neck plane, which discards the bust's shoulders, chest and
     clothing completely: everything below the plane is removed. ``--head-cut-height`` gives an
     explicit fraction of the head mesh's height from its bottom; by default the plane is
     auto-detected as the narrowest horizontal cross-section below the chin (the bottom 60% of
     the head mesh), falling back to ``DEFAULT_HEAD_CUT_HEIGHT_FRACTION``.
3. The head is uniformly scaled by the ratio of the two **head regions** -- the body's head slot
   above its scale-anchor plane divided by the head mesh's head region above its own (the
   narrower-axis skull band width is the fallback when a head-region measurement degenerates) -- so
   the grafted head fills exactly the slot it replaces instead of coming out at the bobblehead size
   the old neck-ring ratio produced. The body's scale anchor is always the auto-detected neck
   pinch, whatever cut plane is used, so the cut height never changes the head size.
   ``--head-scale-multiplier`` multiplies that auto-computed factor to
   dial proportions precisely without touching any of the alignment math. It is translated so the
   centre of the head's cut neck ring (outline-polygon centroid, independent of vertex density)
   sits directly on the centre of the body's cut neck ring, with the head's ring embedded only
   ``DEFAULT_EMBED_FRACTION`` (a small fraction of body height) below the body's cut plane -- just
   enough overlap for a watertight union without swallowing the neck. Before the cut, the body's
   neck vertices are funnelled onto the head ring (``taper_body_neck``) so the two necks meet with
   no step. ``blend_radius`` sets the
   seam smoothing band half-width only; the overlap band is the only region where the two meshes
   interact.
4. The parts are unioned (manifold3d / Blender exact boolean) and only vertices within
   ``blend_radius`` of the cut plane are smoothed (Laplacian band / vertex-group-weighted Smooth
   modifier, ``SMOOTHING_ITERATIONS`` passes; the weights fade linearly to zero at the band edge,
   well below the chin/jaw). High-octree facial detail -- eyes, nose, lips, ears -- sits far from
   the seam and is preserved untouched.

Hunyuan3D meshes are usually not watertight volumes (marching-cubes seams leave non-manifold
edges), which manifold3d rejects. The pure-Python backend therefore escalates through a repair
ladder until the union succeeds, logging the path it used: ``direct`` (inputs already clean),
``trimesh_repair`` (degenerate/duplicate faces, winding, holes), ``pymeshfix``
(``pymeshfix.clean_from_arrays`` -- MIT-licensed and detail-preserving; recommended for real
outputs) or ``voxel_remesh`` (last resort: voxel fill + marching cubes at 512^3). The Blender
backend's exact boolean handles non-manifold inputs natively and needs no repair.

Output naming follows the pipeline convention: the merged file inherits the body GLB's prefix and
ComfyUI counter (``ComfyUI_00002_.glb`` -> ``ComfyUI_merged_python_00002_.glb``), tagged with the
backend that actually ran, so earlier runs and side-by-side backend tests never overwrite each
other. Pass ``--output`` to place the file somewhere else explicitly.

Standalone use::

    python -m pipeline_installer.runtime.merge_head_body --body BODY.glb --head HEAD.glb
                                                         [--output OUT.glb]
                                                         [--body-cut-height F] [--head-cut-height F]
                                                         [--blend-radius F] [--head-scale-multiplier F]
                                                         [--force-python-merge]
                                                         [--blender PATH]

prints a JSON summary (backend, output, vertex/face counts, bounding box, detected neck cut
fractions, the applied scale factor next to the old neck-ratio scale and the raw auto-computed
ratio it was derived from, and every scale-anchor measurement) on stdout.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

from .headcrop import _COMFY_STEM_RE

BACKEND_BLENDER = "blender"
BACKEND_PYTHON = "python"
BACKENDS = (BACKEND_BLENDER, BACKEND_PYTHON)

DEFAULT_BODY_CUT_HEIGHT_FRACTION = 0.87   # fallback neck plane, fraction of body height from the feet
DEFAULT_HEAD_CUT_HEIGHT_FRACTION = 0.30   # fallback mid-neck plane, fraction of head height from its bottom
DEFAULT_BLEND_RADIUS_FRACTION = 0.03      # seam smoothing band half-width, fraction of body height
DEFAULT_EMBED_FRACTION = 0.005            # neck overlap depth for a watertight union, fraction of body height
SMOOTHING_ITERATIONS = 24                 # localized Laplacian / Smooth passes on the seam band only; the head mesh is dense, so a few passes only round off sub-millimetre creases
MERGE_TIMEOUT_SECS = 3600                 # a 1.6M-face head boolean can be slow on CPU
REPORT_MARKER = "EIDOLON_MERGE_REPORT"

# Surface pit/spike clamp + volume-preserving Taubin polish (runs per mesh before merging).
PIT_SPIKE_PASSES = 5                      # outlier-clamp passes for shoulder craters / spikes
PIT_SPIKE_SIGMA = 2.5                     # median-absolute-deviation threshold for flagging a pit or spike
PIT_SPIKE_BLEND = 0.85                    # how strongly a flagged vertex snaps toward its neighbor average
TAUBIN_ITERATIONS_BODY = 16                # gentle volume-preserving polish for stair-stepping facets on the body
TAUBIN_ITERATIONS_HEAD = 8                # lighter polish on the high-octree head to keep eyes/lips crisp
TAUBIN_LAMBDA = 0.50                      # forward shrink step
TAUBIN_MU = -0.53                         # backward inflate step (keeps overall volume intact)

# Auto-detection of the neck pinch: the narrowest horizontal cross-section inside these windows
# (fractions of each mesh's height, measured from the bottom). The body window skips the top 3%
# so the tapering crown cap can never win over the real neck; the head window stops at 60% so the
# search stays below the chin/jaw flare. Detection is backend-agnostic: it measures the maximum
# horizontal extent of the mesh vertices in a thin slab around each candidate plane (pure numpy,
# identical results in the Python and Blender backends).
BODY_NECK_WINDOW = (0.80, 0.97)
HEAD_NECK_WINDOW = (0.05, 0.60)
# Hunyuan3D body meshes have no neck cylinder above the pinch: the narrowest slab sits right under
# the chin, so raising the cut slices the jaw and drags the neck centre forward. The collar ledge is
# removed by tapering the body neck onto the head ring (taper_body_neck) instead of by cutting
# higher. The auto-scale anchor is always the detected pinch (MergePlan.scale_anchor_z), whatever
# cut plane is chosen, so moving the cut never shrinks the head.
BODY_CUT_RAISE_FRACTION = 0.0             # optional lift of the auto-detected cut; the pinch already sits at the chin base, so >0 enters the jaw
BODY_NECK_FALLBACK_WINDOW = (0.62, 0.97)  # rescan used when the pinch lands on the default window's lower edge (short, 4-5 head figures)
NECK_SCAN_SAMPLES = 64          # candidate planes sampled across each detection window
SLAB_THICKNESS_FRACTION = 0.004  # slab half-thickness around a candidate plane, fraction of mesh height
RING_SLAB_FRACTION = 0.002      # thinner slab for ring centre/extent measurement, so chin vertices just above the pinch stay out
RING_OUTLINE_BINS = 48          # angular bins for the density-independent ring outline
CHIN_RADIUS_RATIO = 1.5         # the chin starts where >= CHIN_VERTEX_SHARE of a slab lies beyond this multiple of the neck radius
CHIN_VERTEX_SHARE = 0.05        # share of slab vertices (and at least CHIN_MIN_VERTICES) that must exceed the radius: one outlier never fires
CHIN_MIN_VERTICES = 8
CHIN_SCAN_FRACTION = 0.15       # how far above the pinch (fraction of body height) the chin search looks
CHIN_CLEARANCE_FRACTION = 0.005  # the body cut stays at least this far (fraction of body height) below the chin onset
TAPER_HEIGHT_FRACTION = 0.04    # height of the funnel that narrows the body neck onto the head ring, fraction of body height
TAPER_TARGET_RATIO = 1.01       # body ring ends a hair outside the head's neck outline, so the head wall emerges from it
TAPER_RADIUS_FULL = 1.3         # funnel weight is 1 inside this ring-normalised radius (ellipse units) ...
TAPER_RADIUS_FADE = 2.6         # ... and fades to 0 here, so the shoulders keep their shape
TAPER_SCALE_LIMITS = (0.25, 1.25)  # radial factor bounds: shrink to a quarter, grow by at most a quarter
SMOOTH_MAX_DISPLACEMENT = 0.25  # seam smoothing may move a vertex at most this fraction of the blend band half-width
SKULL_BANDS = {                 # fallback scale anchors when a head-region measurement degenerates
    "body": (0.88, 1.0),        # narrower horizontal extent inside the body's head region
    "head": (0.55, 1.0),        # narrower horizontal extent inside the head mesh's skull region
}

# Standard Windows install locations, newest version first when several exist.
STANDARD_BLENDER_GLOBS = (
    r"C:\Program Files\Blender Foundation\Blender *\blender.exe",
    r"C:\Program Files (x86)\Blender Foundation\Blender *\blender.exe",
    str(Path.home() / "AppData" / "Local" / "Programs" / "Blender Foundation" / "Blender *" / "blender.exe"),
)

BLENDER_SCRIPT_RELPATH = ("scripts", "merge_head_body_blender.py")

VOXEL_REMESH_RESOLUTION = 512  # last-resort rung: voxel grid edge count along the mesh's longest axis
REPAIR_PATHS = ("direct", "trimesh_repair", "pymeshfix", "voxel_remesh")


class MergeError(RuntimeError):
    pass


@dataclass
class MergeReport:
    """What actually ran and what it produced; serialized into the run's JSON summary."""

    backend: str
    output: Path
    vertices: int
    faces: int
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    repair_path: str = ""  # pure-Python backend only: "direct" / "trimesh_repair" / "pymeshfix" / "voxel_remesh"
    body_cut_fraction: Optional[float] = None   # neck cut plane of the body (fraction of its height)
    head_cut_fraction: Optional[float] = None   # mid-neck cut plane of the head (fraction of its height)
    scale_anchor_fraction: Optional[float] = None  # body head-slot measurement plane (pre-raise auto-detect)
    scale_factor: Optional[float] = None        # uniform scale applied to the head mesh (auto x multiplier)
    scale_source: str = ""                      # "head_height" (region ratio) or "skull_width" (fallback)
    auto_scale: Optional[float] = None          # the raw computed ratio before --head-scale-multiplier
    head_scale_multiplier: Optional[float] = None  # proportion dial applied on top of auto_scale
    neck_scale: Optional[float] = None          # old neck-ring-ratio scale, reported for comparison
    neck_widths: Optional[tuple[float, float]] = None  # (body, head) neck ring widths at the cut planes
    head_region_heights: Optional[tuple[float, float]] = None  # (body, head) heights above their cut planes
    skull_widths: Optional[tuple[float, float]] = None        # (body, head) narrower-axis skull band widths
    body_cut_z: Optional[float] = None          # absolute body cut height (body coordinates)
    head_cut_z: Optional[float] = None          # absolute head cut height (head coordinates, before scaling)
    chin_onset_fraction: Optional[float] = None  # body chin onset above the pinch (fraction of body height)
    taper_ratio: Optional[tuple[float, float]] = None  # per-axis body-ring -> head-ring scale applied by the taper

    def as_dict(self) -> dict:
        data = {
            "backend": self.backend,
            "output": str(self.output),
            "vertices": self.vertices,
            "faces": self.faces,
            "bounds_min": list(self.bounds_min),
            "bounds_max": list(self.bounds_max),
        }
        if self.repair_path:
            data["repair_path"] = self.repair_path
        if self.body_cut_fraction is not None:
            data["body_cut_fraction"] = round(self.body_cut_fraction, 5)
        if self.head_cut_fraction is not None:
            data["head_cut_fraction"] = round(self.head_cut_fraction, 5)
        if self.scale_anchor_fraction is not None:
            data["scale_anchor_fraction"] = round(self.scale_anchor_fraction, 5)
        if self.scale_factor is not None:
            data["scale_factor"] = round(self.scale_factor, 5)
        if self.scale_source:
            data["scale_source"] = self.scale_source
        if self.auto_scale is not None:
            data["auto_scale"] = round(self.auto_scale, 5)
        if self.head_scale_multiplier is not None:
            data["head_scale_multiplier"] = round(self.head_scale_multiplier, 5)
        if self.neck_scale is not None:
            data["neck_scale"] = round(self.neck_scale, 5)
        for key, pair in (
            ("neck_widths", self.neck_widths),
            ("head_region_heights", self.head_region_heights),
            ("skull_widths", self.skull_widths),
            ("taper_ratio", self.taper_ratio),
        ):
            if pair is not None:
                data[key] = [round(pair[0], 5), round(pair[1], 5)]
        for key, value in (
            ("body_cut_z", self.body_cut_z),
            ("head_cut_z", self.head_cut_z),
            ("chin_onset_fraction", self.chin_onset_fraction),
        ):
            if value is not None:
                data[key] = round(value, 5)
        return data


# -- backend selection ------------------------------------------------------------------
def find_blender(configured: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Locate blender.exe: an explicitly configured path first, then PATH, then standard installs.

    ``configured`` comes from the install configuration (``install.json``'s ``blender_path``).
    Returns None when nothing is found -- callers fall back to the pure-Python backend.
    """
    if configured:
        path = Path(configured)
        if path.is_file():
            return path
    found = shutil.which("blender")
    if found:
        return Path(found)
    candidates: list[Path] = []
    for pattern in STANDARD_BLENDER_GLOBS:
        candidates.extend(Path(p) for p in glob.glob(pattern))
    if candidates:
        return max(candidates)  # highest version directory name wins ("Blender 5.2" > "Blender 4.0")
    return None


def select_backend(force_python: bool = False, blender_path: Optional[Union[str, Path]] = None) -> tuple[str, Optional[Path]]:
    """Decide which backend runs the merge; returns (backend_name, blender_exe_or_None).

    ``force_python`` always yields the pure-Python backend even when Blender is installed.
    Otherwise the Blender backend wins when blender.exe is found, with a clean fallback to
    pure Python when it is not.
    """
    if force_python:
        return BACKEND_PYTHON, None
    exe = find_blender(blender_path)
    if exe is not None:
        return BACKEND_BLENDER, exe
    return BACKEND_PYTHON, None


# -- naming ------------------------------------------------------------------------------
def merged_filename(body_path: Union[str, Path], backend_tag: Optional[str] = None) -> str:
    """Dynamic output name inheriting the body GLB's prefix and ComfyUI counter.

    ``ComfyUI_00002_.glb`` + ``"python"`` -> ``ComfyUI_merged_python_00002_.glb``; without a
    backend tag -> ``ComfyUI_merged_00002_.glb``. Files without a counter suffix fall back to
    ``<stem>_merged[_<backend>].glb`` (same convention as headcrop.head_filename).
    """
    if backend_tag is not None and backend_tag not in BACKENDS:
        raise MergeError(f"unknown merge backend tag {backend_tag!r}; expected one of {BACKENDS}")
    stem = Path(body_path).stem
    match = _COMFY_STEM_RE.match(stem)
    tag = f"_{backend_tag}" if backend_tag else ""
    if match:
        return f"{match.group('prefix')}_merged{tag}_{match.group('counter')}.glb"
    return f"{stem}_merged{tag}.glb"


def resolve_output(body_path: Path, output: Optional[Union[str, Path]] = None, backend_tag: Optional[str] = None) -> Path:
    """Explicit --output wins; otherwise the dynamically named file next to the body GLB."""
    if output is not None:
        return Path(output)
    return Path(body_path).parent / merged_filename(body_path, backend_tag)


def glb_mesh_object_names(path: Path) -> Optional[list[str]]:
    """Names of the mesh-bearing nodes stored in a GLB, read straight from its JSON chunk.

    Only the GLB header and JSON chunk are parsed (no vertex decoding), so this is instant even for
    a 100+ MB merged output. Returns None when the file is not a readable GLB. Used to confirm that
    no cutter box or temporary mesh survived into the exported file.
    """
    import struct

    try:
        with open(path, "rb") as handle:
            magic, _version, _length = struct.unpack("<III", handle.read(12))
            if magic != 0x46546C67:  # 'glTF'
                return None
            chunk_length, chunk_type = struct.unpack("<II", handle.read(8))
            if chunk_type != 0x4E4F534A:  # the first chunk is always the JSON payload
                return None
            document = json.loads(handle.read(chunk_length).decode("utf-8"))
    except (OSError, struct.error, ValueError, UnicodeDecodeError):
        return None
    names = [str(node.get("name", "")) for node in document.get("nodes", []) if "mesh" in node]
    return names or [f"mesh{i}" for i in range(len(document.get("meshes", [])))]


def _verify_single_mesh_output(output_path: Path) -> None:
    """Confirm the exported GLB holds exactly one mesh object (no leftover cutter/temp meshes)."""
    names = glb_mesh_object_names(output_path)
    if names is None:
        print(f"Output check: could not parse {output_path.name} as a GLB; skipping verification.",
              file=sys.stderr)
    elif len(names) == 1:
        print(f"Output check: {output_path.name} contains exactly one mesh object ({names[0]!r}).")
    else:
        print(f"Warning: {output_path.name} contains {len(names)} mesh objects ({names}); "
              "expected exactly one merged mesh.", file=sys.stderr)


# -- shared alignment math -----------------------------------------------------------------
def up_axis(extents: Sequence[float]) -> int:
    """The up axis is the largest bounding-box extent (a standing figure is tallest along it)."""
    return int(max(range(3), key=lambda i: float(extents[i])))


def cut_plane_height(bounds_min: float, bounds_max: float, cut_height_fraction: float) -> float:
    """Absolute coordinate of a cut plane along the up axis from a fraction of the mesh height."""
    if not 0.0 < cut_height_fraction < 1.0:
        raise MergeError(f"cut height must be a fraction between 0 and 1, got {cut_height_fraction:g}")
    return bounds_min + cut_height_fraction * (bounds_max - bounds_min)


def largest_component_face_mask(faces) -> "object":
    """Boolean mask selecting the faces of the largest vertex-connected component.

    Hunyuan3D GLB outputs carry stray marching-cubes fragments -- thousands of tiny disconnected
    shells scattered around the real mesh -- which survive the neck cuts as sliver shells and
    pollute both boolean backends, so every input mesh is reduced to its largest connected
    component first. Connectivity is shared-vertex through face edges, computed with a vectorized
    numpy BFS in CSR form (no scipy), so the Blender backend -- whose bundled Python has no scipy
    -- gets byte-identical results from this same shared helper. Returns a boolean mask over the
    rows of ``faces`` (True = keep); an empty input yields an empty mask.
    """
    import numpy as np

    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    n_vertices = int(faces.max()) + 1
    # Undirected adjacency in CSR form: every face contributes its three edges in both directions.
    src = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).ravel()
    dst = np.concatenate([faces[:, [1, 2]], faces[:, [2, 0]], faces[:, [0, 1]]]).ravel()
    order = np.argsort(src, kind="stable")
    adjacency = dst[order]
    counts = np.bincount(src, minlength=n_vertices)
    starts = np.concatenate([[0], np.cumsum(counts)])

    labels = -np.ones(n_vertices, dtype=np.int64)
    next_label = 0
    for seed in range(n_vertices):
        if labels[seed] >= 0:
            continue
        labels[seed] = next_label
        frontier = np.array([seed], dtype=np.int64)
        while frontier.size:
            # Vectorized neighbour gathering: one contiguous CSR block per frontier vertex.
            block_counts = counts[frontier]
            total = int(block_counts.sum())
            block_starts = np.repeat(
                starts[frontier] - np.concatenate([[0], np.cumsum(block_counts)])[:-1], block_counts)
            neighbours = adjacency[block_starts + np.arange(total)]
            fresh = neighbours[labels[neighbours] < 0]
            labels[fresh] = next_label
            frontier = np.unique(fresh)
        next_label += 1

    # Every vertex of a face shares its component by construction (the face's own edges connect them).
    face_labels = labels[faces[:, 0]]
    sizes = np.bincount(face_labels, minlength=next_label)
    return face_labels == int(np.argmax(sizes))


def _slab_half(mesh_span: float, fraction: float = SLAB_THICKNESS_FRACTION) -> float:
    """Half-thickness of the vertex slab used to measure a horizontal cross-section."""
    return max(float(mesh_span) * fraction, 1e-9)


def _slab_points(coords, up: int, z: float, span: float, fraction: float = SLAB_THICKNESS_FRACTION):
    """Mesh vertices in a thin horizontal slab around ``z``, widening until the slab is non-empty.

    Dense meshes always hit on the first try; the widening ladder (x4 steps up to a quarter of the
    mesh height) only matters for coarse meshes whose vertices are sparse along the up axis, so
    detection degrades gracefully instead of reporting empty cross-sections. Returns None when
    even the widest slab holds no vertices.
    """
    import numpy as np

    heights = coords[:, up]
    cap = span * 0.25
    thicknesses: list[float] = []
    half = _slab_half(span, fraction)
    while half <= cap:
        thicknesses.append(half)
        half *= 4.0
    if thicknesses[-1] < cap:
        thicknesses.append(cap)
    for thickness in thicknesses:
        points = coords[np.abs(heights - z) <= thickness]
        if len(points):
            return points
    return None


def detect_neck_cut_fraction(vertices, up: int, window: Sequence[float], fallback: float) -> tuple[float, float]:
    """Auto-detect a mid-neck cut plane as the narrowest horizontal cross-section in ``window``.

    ``vertices`` is an (N, 3) array of world-space mesh coordinates and ``window`` is a
    (lo_frac, hi_frac) pair of height fractions. Every candidate plane samples the maximum
    horizontal extent of the vertices in a thin slab around it; the narrowest sample wins. This is
    pure numpy so both backends detect identically. Returns ``(fraction, width)``; when no sample
    has geometry (degenerate mesh) the ``fallback`` fraction is returned with width 0.0.
    """
    import numpy as np

    coords = np.asarray(vertices, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] == 0:
        return fallback, 0.0
    heights = coords[:, up]
    z_lo, z_hi = float(heights.min()), float(heights.max())
    span = z_hi - z_lo
    if span <= 0.0:
        return fallback, 0.0
    others = [i for i in range(3) if i != up]
    fracs = np.linspace(float(window[0]), float(window[1]), NECK_SCAN_SAMPLES)
    widths = np.full(fracs.shape, np.inf)
    for index, fraction in enumerate(fracs):
        points = _slab_points(coords, up, z_lo + fraction * span, span)
        if points is not None:
            extents = points[:, others].max(axis=0) - points[:, others].min(axis=0)
            widths[index] = float(extents.max())
    usable = np.isfinite(widths) & (widths > 0.0)
    if not bool(usable.any()):
        return fallback, 0.0
    best = int(np.argmin(np.where(usable, widths, np.inf)))
    return float(fracs[best]), float(widths[best])


def ring_outline_center(points2d, bins: int = RING_OUTLINE_BINS):
    """Area centroid of the ring's outline polygon (outermost vertex per angular bin).

    Unlike the vertex mean it does not follow vertex density, so a dense hair bun or jaw sliver
    inside the slab cannot drag the neck centre toward itself.
    """
    import numpy as np

    pts = np.asarray(points2d, dtype=np.float64)
    centre = (pts.max(axis=0) + pts.min(axis=0)) * 0.5
    rel = pts - centre
    radius = np.hypot(rel[:, 0], rel[:, 1])
    angle = np.arctan2(rel[:, 1], rel[:, 0])
    slot = (((angle + np.pi) / (2.0 * np.pi)) * bins).astype(np.int64) % bins
    order = np.lexsort((-radius, slot))  # per slot, the outermost vertex first
    _slots, first = np.unique(slot[order], return_index=True)
    outline = pts[order[first]]
    if len(outline) < 3:
        return centre
    x, y = outline[:, 0], outline[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = float(cross.sum()) * 0.5
    if abs(area) < 1e-18:
        return outline.mean(axis=0)
    return np.array([((x + x1) * cross).sum(), ((y + y1) * cross).sum()]) / (6.0 * area)


def neck_ring_details(vertices, up: int, z: float):
    """Ring at height ``z``: returns ``(extents, centre3, points2d)`` or None.

    ``extents`` are the two horizontal extents of the slab vertices, ``centre3`` is the ring centre
    (outline-polygon centroid on the horizontal axes, slab mean height on the up axis) and
    ``points2d`` are the slab vertices on the horizontal axes. The slab is the thin
    RING_SLAB_FRACTION slab, widening automatically only when the plane falls in a vertex gap.
    """
    import numpy as np

    coords = np.asarray(vertices, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] == 0:
        return None
    heights = coords[:, up]
    span = float(heights.max() - heights.min())
    if span <= 0.0:
        return None
    points = _slab_points(coords, up, z, span, RING_SLAB_FRACTION)
    if points is None:
        return None
    others = [i for i in range(3) if i != up]
    flat = points[:, others]
    centre = np.zeros(3)
    centre[others] = ring_outline_center(flat)
    centre[up] = float(points[:, up].mean())
    return flat.max(axis=0) - flat.min(axis=0), centre, flat


def neck_ring_measurement(vertices, up: int, z: float):
    """Measure the horizontal ring at height ``z``: returns ``(width, centroid)`` or None.

    ``width`` is the maximum horizontal extent of the ring (its diameter proxy); ``centroid`` is the
    ring centre from ``neck_ring_details`` -- the point the head's ring must be seated on.
    Returns None only when no vertex at all lies near ``z``.
    """
    details = neck_ring_details(vertices, up, z)
    if details is None:
        return None
    extents, centre, _flat = details
    return float(extents.max()), centre


def chin_onset_height(vertices, up: int, pinch_z: float, centre, radius: float):
    """Height above ``pinch_z`` where the chin/jaw starts, or None when no slab shows one.

    Walks slabs upward from the pinch. A slab is chin when at least CHIN_VERTEX_SHARE of its
    vertices (and no fewer than CHIN_MIN_VERTICES) lie beyond CHIN_RADIUS_RATIO x the neck
    ``radius`` from the neck ``centre``, so a single stray vertex can never trigger it.
    Returns the lower edge of the first such slab.
    """
    import numpy as np

    coords = np.asarray(vertices, dtype=np.float64)
    heights = coords[:, up]
    span = float(heights.max() - heights.min())
    if span <= 0.0 or radius <= 0.0:
        return None
    step = 2.0 * _slab_half(span, RING_SLAB_FRACTION)
    chosen = (heights > pinch_z) & (heights <= pinch_z + CHIN_SCAN_FRACTION * span)
    if not bool(chosen.any()):
        return None
    others = [i for i in range(3) if i != up]
    offset = coords[chosen][:, others] - np.asarray(centre, dtype=np.float64)[others]
    reach = np.hypot(offset[:, 0], offset[:, 1])
    slot = ((heights[chosen] - pinch_z) / step).astype(np.int64)
    total = np.bincount(slot)
    beyond = np.bincount(slot[reach > CHIN_RADIUS_RATIO * radius], minlength=len(total))
    needed = np.maximum(CHIN_MIN_VERTICES, np.ceil(CHIN_VERTEX_SHARE * total))
    fired = np.nonzero((total >= 2 * CHIN_MIN_VERTICES) & (beyond >= needed))[0]
    if not len(fired):
        return None
    return float(pinch_z + int(fired[0]) * step)


def _smoothstep(t):
    import numpy as np

    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ring_radial_profile(points2d, centre, bins: int = RING_OUTLINE_BINS):
    """Outer radius of a ring per angular bin about ``centre`` (bin 0 starts at -pi), or None.

    Empty bins are filled by circular interpolation, so a sparse ring still yields a closed profile.
    """
    import numpy as np

    rel = np.asarray(points2d, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    radius = np.hypot(rel[:, 0], rel[:, 1])
    slot = (((np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) / (2.0 * np.pi)) * bins).astype(np.int64) % bins
    profile = np.zeros(bins)
    np.maximum.at(profile, slot, radius)
    filled = profile > 0.0
    if int(filled.sum()) < 3:
        return None
    index = np.arange(bins)
    return np.interp(index, index[filled], profile[filled], period=bins)


def _circular_interp(values, theta):
    """Linear interpolation of per-bin ``values`` (bin 0 starts at -pi) at angles ``theta``."""
    import numpy as np

    bins = len(values)
    position = ((np.asarray(theta) + np.pi) / (2.0 * np.pi)) * bins - 0.5
    low = np.floor(position).astype(np.int64)
    frac = position - low
    return values[low % bins] * (1.0 - frac) + values[(low + 1) % bins] * frac


def taper_body_neck(vertices, up: int, cut_z: float, height: float, centre, body_radii, factors):
    """Draw the body's neck in toward the head's neck, direction by direction, so the cut has no ledge.

    Every vertex is moved toward ``centre`` (the body ring's centre) by the radial ``factors`` of its
    azimuth: the per-bin ratio that makes the body ring's outline equal the head's neck outline at the
    cut plane (never above 1, so it only ever shrinks). The weight is a smoothstep over ``height``
    below ``cut_z`` (0 at the bottom, 1 at the cut) times a radial smoothstep, in units of the body
    ring's own radius, that is 1 inside TAPER_RADIUS_FULL and 0 beyond TAPER_RADIUS_FADE, so the
    shoulders and anything far from the neck axis stay put. Matching the whole outline instead of its
    bounding box is what keeps the head's wall from poking out in some directions and the body's cap
    from standing proud in others. Pure numpy and identical for both backends; returns a new array.
    """
    import numpy as np

    coords = np.asarray(vertices, dtype=np.float64)
    out = coords.copy()
    if height <= 0.0:
        return out
    others = [i for i in range(3) if i != up]
    centre2 = np.asarray(centre, dtype=np.float64)[others]
    body_radii = np.asarray(body_radii, dtype=np.float64)
    factors = np.asarray(factors, dtype=np.float64)

    vertical = _smoothstep((coords[:, up] - (cut_z - height)) / height)
    active = np.nonzero(vertical > 0.0)[0]
    if not len(active):
        return out
    rel = coords[active][:, others] - centre2
    theta = np.arctan2(rel[:, 1], rel[:, 0])
    ring_radius = np.hypot(rel[:, 0], rel[:, 1]) / np.maximum(_circular_interp(body_radii, theta), 1e-12)
    radial = 1.0 - _smoothstep((ring_radius - TAPER_RADIUS_FULL) / (TAPER_RADIUS_FADE - TAPER_RADIUS_FULL))
    weight = vertical[active] * radial
    scale = 1.0 - weight * (1.0 - _circular_interp(factors, theta))
    out[np.ix_(active, others)] = centre2 + rel * scale[:, None]
    return out


def band_min_width(vertices, up: int, lo_frac: float, hi_frac: float) -> float:
    """Minimum horizontal extent of all vertices between two height fractions (skull fallback).

    Taking the *narrower* horizontal axis instead of the widest excludes buns and back hair that
    stretch one axis far past the skull, so the ratio measures skull width rather than hairstyle.
    """
    import numpy as np

    coords = np.asarray(vertices, dtype=np.float64)
    heights = coords[:, up]
    z_lo, z_hi = float(heights.min()), float(heights.max())
    span = z_hi - z_lo
    if span <= 0.0:
        return 0.0
    band = coords[(heights >= z_lo + lo_frac * span) & (heights <= z_lo + hi_frac * span)]
    if len(band) == 0:
        return 0.0
    others = [i for i in range(3) if i != up]
    extents = band[:, others].max(axis=0) - band[:, others].min(axis=0)
    return float(extents.min())


def head_region_height(vertices, up: int, cut_z: float) -> float:
    """Height of the mesh above its cut plane -- the head region that must match the body's slot.

    Both meshes are cut at their own mid-neck plane, so everything above each plane is "neck stub +
    head"; the ratio of the two regions is the scale that makes the grafted head fill exactly the
    slot it replaces. Returns 0.0 when the cut plane sits at or above the mesh top (degenerate).
    """
    import numpy as np

    coords = np.asarray(vertices, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] == 0:
        return 0.0
    return max(float(coords[:, up].max()) - float(cut_z), 0.0)


def head_neck_alignment(
    body_centroid, body_cut_z: float, head_centroid, head_cut_z: float,
    up: int, scale: float, embed: float,
) -> tuple[float, float, float]:
    """Uniform scale + translation that seats the head's cut neck ring on the body's.

    The head is scaled about the origin by ``scale``, then translated so the centroid of its cut
    neck ring lands directly on the centroid of the body's cut neck ring (horizontal axes) with the
    head's ring ``embed`` below the body's cut plane along the up axis -- the embedded stub is what
    makes the boolean union watertight. Returns the translation to apply after scaling.
    """
    if scale <= 0.0:
        raise MergeError(f"head scale factor must be positive, got {scale:g}")
    if embed < 0.0:
        raise MergeError(f"neck embed depth must not be negative, got {embed:g}")
    translation = [0.0, 0.0, 0.0]
    for axis in range(3):
        if axis == up:
            continue
        translation[axis] = float(body_centroid[axis]) - scale * float(head_centroid[axis])
    translation[up] = (body_cut_z - embed) - scale * float(head_cut_z)
    return tuple(translation)


@dataclass
class MergePlan:
    """Everything both backends need to cut, scale and seat the head -- computed once, shared."""

    up: int
    body_cut_fraction: float
    head_cut_fraction: float
    body_cut_z: float                      # absolute plane in the body's loaded coordinates
    scale_anchor_fraction: float           # body head-slot measurement plane as a fraction of body height
    scale_anchor_z: float                  # plane measuring the body's head slot for the auto-scale:
                                           # always the auto-detected neck pinch, independent of body_cut_z
    head_cut_z: float                      # absolute plane in the head's pre-alignment coordinates
    scale: float                           # uniform scale applied to the head mesh (auto x multiplier)
    auto_scale: float                      # the raw computed ratio before --head-scale-multiplier
    head_scale_multiplier: float           # proportion dial applied on top of auto_scale (default 1.0)
    translation: tuple[float, float, float]  # applied after scaling
    embed: float                           # world units the head's neck ring sinks below body_cut_z
    blend_width: float                     # seam smoothing band half-width around body_cut_z
    scale_source: str                      # "head_height" (region ratio) or "skull_width" (fallback)
    neck_scale: float                      # old neck-ring-ratio scale, reported for comparison
    neck_widths: tuple[float, float]       # (body, head) neck ring widths at the cut planes
    head_region_heights: tuple[float, float]  # (body, head) heights above their scale-anchor planes
    skull_widths: tuple[float, float]      # (body, head) narrower-axis skull band widths
    chin_onset_z: Optional[float] = None   # body height where the chin/jaw starts above the pinch (None: not found)
    taper_height: float = 0.0              # funnel height below body_cut_z (0 disables the taper)
    body_ring_centre: tuple[float, float, float] = (0.0, 0.0, 0.0)  # body ring centre at body_cut_z
    taper_radii: tuple[float, ...] = ()    # body ring outer radius per azimuth bin about body_ring_centre
    taper_factors: tuple[float, ...] = ()  # per-bin radial factor (<= 1) that matches the head's neck outline
    chin_onset_fraction: Optional[float] = None  # chin_onset_z as a fraction of body height

    @property
    def taper_ratio(self) -> tuple[float, float]:
        """(smallest, mean) radial factor the taper applies to the body ring at the cut."""
        if not self.taper_factors:
            return (1.0, 1.0)
        return (min(self.taper_factors), sum(self.taper_factors) / len(self.taper_factors))


def detect_body_neck(vertices, up: int, fallback: float) -> tuple[float, float]:
    """Body neck pinch: the default window, rescanned lower when the pinch sits on its lower edge.

    Short (4-5 head) figures have their neck below BODY_NECK_WINDOW, where the default scan lands on
    its lowest sample; a wider rescan then finds the real neck instead.
    """
    fraction, width = detect_neck_cut_fraction(vertices, up, BODY_NECK_WINDOW, fallback)
    edge = BODY_NECK_WINDOW[0] + 1.5 * (BODY_NECK_WINDOW[1] - BODY_NECK_WINDOW[0]) / (NECK_SCAN_SAMPLES - 1)
    if width > 0.0 and fraction <= edge:
        wider, wider_width = detect_neck_cut_fraction(vertices, up, BODY_NECK_FALLBACK_WINDOW, fallback)
        if 0.0 < wider_width < 0.95 * width:
            return wider, wider_width
    return fraction, width


def plan_merge(
    body_vertices, head_vertices, up: int,
    body_cut_height: Optional[float] = None,
    head_cut_height: Optional[float] = None,
    blend_radius: float = DEFAULT_BLEND_RADIUS_FRACTION,
    head_scale_multiplier: float = 1.0,
) -> MergePlan:
    """Resolve both neck cut planes, the scale factor and the seating translation.

    Pure numpy over the two meshes' world-space vertex arrays, so the Python and Blender backends
    produce byte-identical plans. ``body_cut_height`` / ``head_cut_height`` are explicit fractions
    of each mesh's height from its bottom; None auto-detects the neck pinch (see BODY_NECK_WINDOW /
    HEAD_NECK_WINDOW). The scale factor is the body's head-region height above its **scale anchor**
    divided by the head mesh's head-region height above its own -- the ratio that makes the grafted
    head fill exactly the slot it replaces -- falling back to the narrower-axis skull band widths
    when a head region degenerates. The body's scale anchor is always the auto-detected neck pinch,
    even when an explicit ``body_cut_height`` moves the actual cut, so the cut height never changes
    the head size. ``head_scale_multiplier`` multiplies that auto-computed factor
    so proportions can be dialed precisely without changing any of the alignment math; the raw ratio
    is kept on the plan as ``auto_scale`` for reporting. ``blend_radius`` is a fraction of the body
    height and sets only the seam smoothing band half-width; the neck embed depth is the fixed,
    much smaller ``DEFAULT_EMBED_FRACTION`` (just enough overlap for a watertight union).

    The auto body cut sits at the pinch (plus the optional BODY_CUT_RAISE_FRACTION) and is capped
    below the chin onset (``chin_onset_height``). The plan also carries the data for
    ``taper_body_neck``: the body ring at the cut and the head ring it must match.
    """
    import numpy as np

    body = np.asarray(body_vertices, dtype=np.float64)
    head = np.asarray(head_vertices, dtype=np.float64)
    if body.ndim != 2 or head.ndim != 2 or not len(body) or not len(head):
        raise MergeError("Both meshes must contain vertices to plan the merge.")
    body_lo, body_hi = float(body[:, up].min()), float(body[:, up].max())
    head_lo, head_hi = float(head[:, up].min()), float(head[:, up].max())
    body_span, head_span = body_hi - body_lo, head_hi - head_lo
    if body_span <= 0.0 or head_span <= 0.0:
        raise MergeError("The body and head meshes must both have extent along the up axis.")
    if blend_radius <= 0.0:
        raise MergeError(f"blend radius must be positive, got {blend_radius:g}")
    if head_scale_multiplier <= 0.0:
        raise MergeError(f"head scale multiplier must be positive, got {head_scale_multiplier:g}")

    def resolve_cut(vertices, lo, hi, explicit, window, fallback, label):
        if explicit is not None:
            fraction = float(explicit)
            if not 0.0 < fraction < 1.0:
                raise MergeError(f"the {label} cut height must be a fraction between 0 and 1, got {fraction:g}")
            return fraction, cut_plane_height(lo, hi, fraction)
        fraction, _width = detect_neck_cut_fraction(vertices, up, window, fallback)
        return fraction, cut_plane_height(lo, hi, fraction)

    body_cut_fraction, body_cut_z = resolve_cut(
        body, body_lo, body_hi, body_cut_height, BODY_NECK_WINDOW,
        DEFAULT_BODY_CUT_HEIGHT_FRACTION, "body",
    )
    # The detected pinch always anchors the head-region scale, so neither an explicit cut height nor
    # the chin guard below can shrink the head.
    scale_anchor_fraction, _anchor_width = detect_body_neck(body, up, DEFAULT_BODY_CUT_HEIGHT_FRACTION)
    scale_anchor_z = cut_plane_height(body_lo, body_hi, scale_anchor_fraction)
    chin_onset_z = None
    if body_cut_height is None:
        body_cut_fraction = min(scale_anchor_fraction + BODY_CUT_RAISE_FRACTION, BODY_NECK_WINDOW[1])
        body_cut_z = cut_plane_height(body_lo, body_hi, body_cut_fraction)
        pinch_ring = neck_ring_details(body, up, scale_anchor_z)
        if pinch_ring is not None:
            _extents, pinch_centre, pinch_points = pinch_ring
            others = [i for i in range(3) if i != up]
            pinch_radius = float(np.percentile(np.hypot(*(pinch_points - pinch_centre[others]).T), 95))
            chin_onset_z = chin_onset_height(body, up, scale_anchor_z, pinch_centre, pinch_radius)
        if chin_onset_z is not None:
            cap_z = chin_onset_z - CHIN_CLEARANCE_FRACTION * body_span
            if cap_z < body_cut_z:
                print(
                    f"Body neck cut lowered from {body_cut_fraction:.4f} to "
                    f"{(cap_z - body_lo) / body_span:.4f} to stay below the chin onset "
                    f"({(chin_onset_z - body_lo) / body_span:.4f}).",
                    file=sys.stderr,
                )
                body_cut_z = cap_z
                body_cut_fraction = (cap_z - body_lo) / body_span
    elif body_cut_z > scale_anchor_z:
        print(
            f"Warning: the explicit body cut {body_cut_fraction:.4f} lies above the detected neck pinch "
            f"{scale_anchor_fraction:.4f}; it may slice the chin. The head scale still anchors on the pinch.",
            file=sys.stderr,
        )
    head_cut_fraction, head_cut_z = resolve_cut(
        head, head_lo, head_hi, head_cut_height, HEAD_NECK_WINDOW,
        DEFAULT_HEAD_CUT_HEIGHT_FRACTION, "head",
    )

    # Measure both neck rings at their cut planes (the measurement widens its slab automatically
    # when a plane falls in a vertex gap): the rings seat the two meshes and report the old
    # neck-ratio scale next to the applied one, but the scale itself comes from the head regions --
    # the body's head slot above its scale anchor vs the head mesh's head region above its own. A
    # bust crop's neck pinch flares into the shoulders, so scaling by the ring ratio left the skull
    # ~1.5x too large; the region ratio makes the head fill exactly the slot it replaces. The
    # narrower-axis skull band width is the fallback when a head region degenerates.
    body_ring = neck_ring_details(body, up, body_cut_z)
    head_ring = neck_ring_details(head, up, head_cut_z)
    if body_ring is None or head_ring is None:
        raise MergeError(
            "Could not measure the neck rings at the cut planes (no vertices lie near them); "
            "pass explicit --body-cut-height / --head-cut-height fractions."
        )
    body_extents, body_centre, body_points = body_ring
    head_extents, head_centre, _head_points = head_ring

    # The body's head slot is measured at the scale anchor (the detected pinch), never at the
    # actual cut, so the cut height cannot shrink the slot (and therefore the head) it replaces.
    body_region = head_region_height(body, up, scale_anchor_z)
    head_region = head_region_height(head, up, head_cut_z)
    body_skull = band_min_width(body, up, *SKULL_BANDS["body"])
    head_skull = band_min_width(head, up, *SKULL_BANDS["head"])

    if body_region > 0.0 and head_region > 0.0:
        scale = body_region / head_region
        scale_source = "head_height"
    elif body_skull > 0.0 and head_skull > 0.0:
        scale = body_skull / head_skull
        scale_source = "skull_width"
    else:
        raise MergeError(
            "Neither the head regions above the cut planes nor the skull bands could be measured; "
            "cannot scale the head."
        )

    neck_scale = float(body_extents.max()) / float(head_extents.max()) if head_extents.max() > 0.0 else 0.0

    # --head-scale-multiplier dials the proportions on top of the auto-computed ratio; the raw
    # ratio is kept for the report so both numbers are always visible side by side.
    auto_scale = float(scale)
    scale *= float(head_scale_multiplier)

    # The head sinks only far enough below the body's cut plane to guarantee a watertight union;
    # blend_radius is kept solely for the seam smoothing band half-width.
    embed = DEFAULT_EMBED_FRACTION * body_span
    blend_width = float(blend_radius) * body_span
    translation = head_neck_alignment(
        body_centre, body_cut_z, head_centre, head_cut_z, up, scale, embed,
    )

    # Match the body ring to the head's neck outline, azimuth by azimuth: where the head crosses the
    # body's cut plane (its back and sides follow the neck's tilt) and at the head's own cut ring just
    # below the chin; the crossing ring wins except where it juts past CHIN_RADIUS_RATIO x the cut ring
    # (the chin), so the chin that juts forward at the crossing height never pads the throat. The body may grow toward a wider head neck (up to
    # TAPER_SCALE_LIMITS) so the head does not overhang it. TAPER_TARGET_RATIO keeps the body a hair
    # outside so the head emerges from it.
    others = [i for i in range(3) if i != up]
    centre2 = np.asarray(body_centre)[others]
    crossing = neck_ring_details(head, up, head_cut_z + embed / scale) or head_ring
    shift = np.asarray(translation)[others]
    body_radii = ring_radial_profile(body_points, centre2)
    cross_radii = ring_radial_profile(scale * crossing[2] + shift, centre2)
    cut_radii = ring_radial_profile(scale * head_ring[2] + shift, centre2)
    if body_radii is None or cross_radii is None or cut_radii is None:
        body_radii, factors, taper_height = np.ones(RING_OUTLINE_BINS), np.ones(RING_OUTLINE_BINS), 0.0
    else:
        head_radii = np.where(cross_radii > CHIN_RADIUS_RATIO * cut_radii, cut_radii, cross_radii)
        factors = np.clip(head_radii * TAPER_TARGET_RATIO / np.maximum(body_radii, 1e-12), *TAPER_SCALE_LIMITS)
        for _ in range(2):  # circular 3-tap smoothing keeps neighbouring azimuths from kinking
            factors = (np.roll(factors, 1) + factors + np.roll(factors, -1)) / 3.0
        taper_height = TAPER_HEIGHT_FRACTION * body_span
    return MergePlan(
        up=int(up),
        body_cut_fraction=body_cut_fraction,
        head_cut_fraction=head_cut_fraction,
        body_cut_z=body_cut_z,
        scale_anchor_fraction=scale_anchor_fraction,
        scale_anchor_z=scale_anchor_z,
        head_cut_z=head_cut_z,
        scale=float(scale),
        auto_scale=auto_scale,
        head_scale_multiplier=float(head_scale_multiplier),
        translation=translation,
        embed=embed,
        blend_width=blend_width,
        scale_source=scale_source,
        neck_scale=neck_scale,
        neck_widths=(float(body_extents.max()), float(head_extents.max())),
        head_region_heights=(body_region, head_region),
        skull_widths=(body_skull, head_skull),
        chin_onset_z=chin_onset_z,
        chin_onset_fraction=None if chin_onset_z is None else (chin_onset_z - body_lo) / body_span,
        taper_height=taper_height,
        body_ring_centre=tuple(float(v) for v in body_centre),
        taper_radii=tuple(float(v) for v in body_radii),
        taper_factors=tuple(float(v) for v in factors),
    )


def blender_script_path() -> Path:
    """Absolute path of the headless Blender merge script, in development and in the frozen bundle."""
    candidates = [Path(__file__).resolve().parent.joinpath(*BLENDER_SCRIPT_RELPATH)]
    if getattr(sys, "frozen", False):  # PyInstaller onefile: package data lands under _MEIPASS
        meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        candidates.append(meipass.joinpath("pipeline_installer", "runtime", *BLENDER_SCRIPT_RELPATH))
    for path in candidates:
        if path.is_file():
            return path
    raise MergeError(f"The Blender merge script is missing: {candidates[-1]}")


# -- pure-Python backend (trimesh + manifold3d) ----------------------------------------------
PYTHON_DEPS = ("trimesh", "manifold3d", "shapely", "scipy", "rtree")  # shapely/scipy/rtree: trimesh's capped plane slicing (rtree when a cut has several loops)


def _import_python_deps():
    """Import the pure-Python backend's dependencies or fail loudly with the exact install command."""
    import importlib

    missing = []
    for name in PYTHON_DEPS:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise MergeError(
            "The pure-Python merge backend is missing dependencies. Install them with:\n"
            f'  "{sys.executable}" -m pip install {" ".join(missing)}'
        )
    import trimesh
    import manifold3d  # noqa: F401  (trimesh's boolean engine="manifold" loads it itself)
    return trimesh, manifold3d


def _vertex_adjacency_csr(mesh):
    """Undirected sparse adjacency matrix + safe vertex degree vector for fast vectorized smoothing."""
    import numpy as np
    import scipy.sparse as sparse

    edges = mesh.edges_unique
    ones = np.ones(len(edges), dtype=np.float64)
    n = len(mesh.vertices)
    adj = sparse.coo_matrix((ones, (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    adj = adj + adj.T
    degree = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
    return adj, degree


def _clean_pits_and_spikes(
    mesh,
    *,
    label: str = "Mesh",
    spike_passes: int = PIT_SPIKE_PASSES,
    sigma: float = PIT_SPIKE_SIGMA,
    blend: float = PIT_SPIKE_BLEND,
    taubin_iters: Optional[int] = None,
    lamb: float = TAUBIN_LAMBDA,
    mu: float = TAUBIN_MU,
):
    """Flatten isolated craters/spikes and smooth marching-cubes stair-stepping without shrinking."""
    import numpy as np

    if not len(mesh.vertices) or not len(mesh.faces):
        return mesh

    if taubin_iters is None:
        taubin_iters = TAUBIN_ITERATIONS_HEAD if label.lower() == "head" else TAUBIN_ITERATIONS_BODY

    adj, degree = _vertex_adjacency_csr(mesh)
    positions = np.asarray(mesh.vertices, dtype=np.float64).copy()

# 1. 2-ring outlier clamp: catches multi-vertex shoulder craters as well as single spikes.
    total_flagged = 0
    for _ in range(spike_passes):
        avg1 = (adj @ positions) / degree[:, None]
        avg2 = (adj @ avg1) / degree[:, None]
        offset = avg2 - positions
        dist = np.linalg.norm(offset, axis=1)
        med = float(np.median(dist))
        mad = float(np.median(np.abs(dist - med)))
        threshold = max(med + sigma * (1.4826 * mad), 1e-6)
        outliers = dist > threshold
        count = int(outliers.sum())
        if count == 0:
            break
        positions[outliers] += blend * offset[outliers]
        total_flagged += count

    # 2. Taubin (lambda/mu) smoothing: removes sawtooth facets while preserving volume & likeness.
    for _ in range(taubin_iters):
        avg = (adj @ positions) / degree[:, None]
        positions += lamb * (avg - positions)
        avg = (adj @ positions) / degree[:, None]
        positions += mu * (avg - positions)

    cleaned = mesh.copy()
    cleaned.vertices = positions
    print(
        f"{label} surface clean: clamped {total_flagged} pit/spike vertices "
        f"({spike_passes} passes max), ran {taubin_iters} Taubin polish passes.",
        file=sys.stderr,
    )
    return cleaned


def _keep_largest_component(mesh, label: str):
    """Reduce a loaded mesh to its largest connected component; logs what was dropped.

    Hunyuan3D GLB outputs carry stray marching-cubes fragments (thousands of tiny disconnected
    shells); they survive the neck cuts as sliver shells and pollute the boolean union, so both
    backends filter them out before planning. Returns the trimmed mesh (or the original when it is
    already a single component).
    """
    import numpy as np
    import trimesh

    mask = largest_component_face_mask(mesh.faces)
    kept_faces = int(mask.sum())
    if kept_faces == len(mesh.faces):
        print(f"{label} mesh: single connected component ({kept_faces} faces).", file=sys.stderr)
        return mesh
    faces = mesh.faces[mask]
    used = np.unique(faces)
    remap = np.full(len(mesh.vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    trimmed = trimesh.Trimesh(vertices=mesh.vertices[used], faces=remap[faces], process=False)
    print(
        f"{label} mesh: kept the largest connected component ({kept_faces} of {len(mesh.faces)} "
        f"faces); dropped {len(mesh.faces) - kept_faces} stray fragment faces.",
        file=sys.stderr,
    )
    return trimmed


def _repair_trimesh(mesh):
    """Surgical trimesh repair: drop degenerate/duplicate faces, fix winding, fill holes."""
    fixed = mesh.copy()
    fixed.merge_vertices()
    fixed.update_faces(fixed.nondegenerate_faces(height=1e-8))
    fixed.update_faces(fixed.unique_faces())
    import trimesh.repair

    trimesh.repair.fix_normals(fixed)
    trimesh.repair.fill_holes(fixed)
    return fixed


def _repair_pymeshfix(mesh):
    """Repair to a watertight manifold volume with pymeshfix.clean_from_arrays (MIT-licensed).

    Preserves far more of the original surface detail than voxel remeshing; this is the rung meant
    for real Hunyuan3D outputs, whose marching-cubes seams leave thousands of non-manifold edges.
    Raises ImportError when pymeshfix is not installed (the ladder then skips this rung).
    """
    import numpy as np
    import pymeshfix

    vertices, faces = pymeshfix.clean_from_arrays(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
    )
    import trimesh

    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _repair_voxel(mesh):
    """Last resort: voxel-fill the mesh and re-mesh with marching cubes into a clean volume.

    Guarantees a watertight manifold output but resamples the surface at
    ``VOXEL_REMESH_RESOLUTION`` voxels along the longest axis, softening fine detail. Raises
    ImportError when scikit-image is not installed (the ladder then fails loudly).
    """
    import numpy as np

    pitch = float(np.max(mesh.extents)) / VOXEL_REMESH_RESOLUTION
    # max_iter=None lets trimesh compute the subdivision depth from the longest edge; the default
    # cap of 10 is too shallow when the mesh's edges are much longer than one voxel.
    voxels = mesh.voxelized(pitch=pitch, max_iter=None).fill()
    import trimesh.voxel.ops

    return trimesh.voxel.ops.matrix_to_marching_cubes(voxels.matrix, pitch=voxels.pitch)


def _union_with_repairs(trimesh, parts):
    """Boolean-union ``parts`` with manifold3d, escalating repairs until it accepts them.

    Hunyuan3D meshes carry non-manifold edges that manifold3d rejects ("Not all meshes are
    volumes!" / "ManifoldError: Not manifold"). Each rung below is tried in order and the path
    that worked is logged and returned: ``direct``, ``trimesh_repair``, ``pymeshfix`` or
    ``voxel_remesh``. Raises MergeError (loudly) when every rung fails.
    """

    def attempt(meshes):
        return trimesh.boolean.union(meshes, engine="manifold")

    try:  # 1. direct: the inputs may already be clean volumes
        return attempt(parts), "direct"
    except Exception as exc:
        print(f"Merge repair: direct union failed ({exc}); escalating.", file=sys.stderr)

    try:  # 2. surgical trimesh repair chain
        repaired = [_repair_trimesh(mesh) for mesh in parts]
        return attempt(repaired), "trimesh_repair"
    except Exception as exc:
        print(f"Merge repair: the trimesh repair chain was not enough ({exc}); escalating.", file=sys.stderr)

    try:  # 3. pymeshfix (optional dependency; skipped with a log line when absent)
        fixed = [_repair_pymeshfix(mesh) for mesh in parts]
    except ImportError:
        fixed = None
        print("Merge repair: pymeshfix is not installed; skipping that rung.", file=sys.stderr)
    if fixed is not None:
        try:
            return attempt(fixed), "pymeshfix"
        except Exception as exc:
            print(f"Merge repair: pymeshfix was not enough ({exc}); escalating.", file=sys.stderr)

    try:  # 4. voxel remesh via marching cubes (optional dependency: scikit-image)
        remeshed = [_repair_voxel(mesh) for mesh in parts]
        return attempt(remeshed), "voxel_remesh"
    except ImportError as exc:
        raise MergeError(
            "The pure-Python merge could not union the meshes and no repair rung is available. "
            f'Install them with:\n  "{sys.executable}" -m pip install pymeshfix scikit-image\n'
            f"(original error: {exc})"
        ) from exc
    except Exception as exc:
        raise MergeError(
            f"The manifold boolean union failed after every repair rung ({', '.join(REPAIR_PATHS)}): {exc}"
        ) from exc


def _smooth_seam_band(mesh, up: int, cut_z: float, blend_radius: float) -> int:
    """Laplacian-smooth the vertices within ``blend_radius`` of the cut plane, fading out toward its edge.

    The weight falls linearly from 1 on the cut plane to 0 at ``blend_radius`` (the same falloff the
    Blender backend's weighted Smooth modifier uses), so facial detail (eyes, nose, lips, ears) that
    sits far from the seam is never touched. Vectorised over a sparse adjacency matrix, so many
    passes stay cheap on a million-vertex mesh. Returns the number of vertices in the band.
    """
    import numpy as np

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    weight = np.clip(1.0 - np.abs(vertices[:, up] - cut_z) / blend_radius, 0.0, 1.0)
    band = np.nonzero(weight > 0.0)[0]
    if band.size == 0:
        return 0
    adjacency, degree = _vertex_adjacency_csr(mesh)
    positions = vertices.copy()
    for _ in range(SMOOTHING_ITERATIONS):
        average = (adjacency @ positions) / degree[:, None]
        positions[band] += (0.5 * weight[band])[:, None] * (average[band] - positions[band])
    delta = positions - vertices
    limit = SMOOTH_MAX_DISPLACEMENT * blend_radius
    moved = np.linalg.norm(delta, axis=1)
    over = moved > limit
    if bool(over.any()):  # a runaway pass on sliver triangles must never relocate a vertex far
        positions[over] = vertices[over] + delta[over] * (limit / moved[over])[:, None]
    mesh.vertices = positions
    return int(band.size)


def merge_python(
    body_path: Path,
    head_path: Path,
    output_path: Path,
    body_cut_height: Optional[float] = None,
    head_cut_height: Optional[float] = None,
    blend_radius: float = DEFAULT_BLEND_RADIUS_FRACTION,
    head_scale_multiplier: float = 1.0,
) -> MergeReport:
    """Slice, align, boolean-union and locally smooth the two meshes with trimesh + manifold3d.

    Raises MergeError (loudly, never silently skips) when the dependencies are missing, a mesh
    cannot be loaded, or the union comes back empty.
    """
    trimesh, _manifold = _import_python_deps()
    from trimesh.intersections import slice_mesh_plane

    try:
        body = trimesh.load(str(body_path), force="mesh")
    except Exception as exc:
        raise MergeError(f"Could not load the body mesh {body_path}: {exc}") from exc
    try:
        head = trimesh.load(str(head_path), force="mesh")
    except Exception as exc:
        raise MergeError(f"Could not load the head mesh {head_path}: {exc}") from exc
    if not len(body.faces) or not len(head.faces):
        raise MergeError("The body and head meshes must both contain triangles.")

    # Stray marching-cubes fragments would survive the neck cuts as sliver shells and pollute the
    # boolean union; reduce both meshes to their largest connected component first.
    body = _keep_largest_component(body, "Body")
    head = _keep_largest_component(head, "Head")
    body = _clean_pits_and_spikes(body, label="Body")
    head = _clean_pits_and_spikes(head, label="Head")

    up = up_axis(body.extents)
    plan = plan_merge(body.vertices, head.vertices, up, body_cut_height, head_cut_height,
                      blend_radius, head_scale_multiplier)
    print(
        f"Neck cuts: body {plan.body_cut_fraction:.4f} of its height (z={plan.body_cut_z:.4f}), "
        f"head {plan.head_cut_fraction:.4f} of its height (z={plan.head_cut_z:.4f}).",
        file=sys.stderr,
    )
    multiplier_note = "" if plan.head_scale_multiplier == 1.0 else (
        f" x head-scale-multiplier {plan.head_scale_multiplier:g}"
    )
    print(
        f"Head scale {plan.scale:.4f} from {plan.scale_source}: auto ratio {plan.auto_scale:.4f}"
        f"{multiplier_note} (old neck-ratio scale was "
        f"{plan.neck_scale:.4f}); head-region heights {plan.head_region_heights[0]:.4f} body / "
        f"{plan.head_region_heights[1]:.4f} head, skull widths {plan.skull_widths[0]:.4f} / "
        f"{plan.skull_widths[1]:.4f}, neck rings {plan.neck_widths[0]:.4f} / "
        f"{plan.neck_widths[1]:.4f}.",
        file=sys.stderr,
    )

    # Cut each mesh at its own neck plane first (slice_mesh_plane keeps the side the normal points
    # toward; cap=True seals the cut): the body keeps everything below its plane, the head keeps
    # everything above its own mid-neck plane -- the bust's shoulders, chest and clothing are
    # discarded with it. The body neck is funnelled onto the head ring first so the cap has no ledge.
    body.vertices = taper_body_neck(
        body.vertices, plan.up, plan.body_cut_z, plan.taper_height, plan.body_ring_centre,
        plan.taper_radii, plan.taper_factors,
    )
    down = [0.0, 0.0, 0.0]
    down[plan.up] = -1.0
    body_origin = [0.0, 0.0, 0.0]
    body_origin[plan.up] = plan.body_cut_z
    body_cut = slice_mesh_plane(body, plane_normal=down, plane_origin=body_origin, cap=True)
    if not len(body_cut.faces):
        raise MergeError("Cutting the body at its neck plane removed everything; check --body-cut-height.")

    up_normal = [0.0, 0.0, 0.0]
    up_normal[plan.up] = 1.0
    head_origin = [0.0, 0.0, 0.0]
    head_origin[plan.up] = plan.head_cut_z
    head_cut = slice_mesh_plane(head, plane_normal=up_normal, plane_origin=head_origin, cap=True)
    if not len(head_cut.faces):
        raise MergeError("Cutting the head at its neck plane removed everything; check --head-cut-height.")

    # Seat the cut head: uniform scale about the origin, then translate so its neck ring's centroid
    # lands on the body's neck ring's centroid, embedded just below the body's cut plane (plan.embed
    # is the small watertight-union overlap, not the smoothing band).
    head_cut.apply_scale(plan.scale)
    head_cut.apply_translation(plan.translation)

    merged, repair_path = _union_with_repairs(trimesh, [body_cut, head_cut])
    print(f"Merge repair path: {repair_path}", file=sys.stderr)
    if merged.is_empty or not len(merged.faces):
        raise MergeError(
            "The boolean union came back empty; the inputs are probably not watertight. "
            "Try the Blender backend (drop --force-python-merge) or repair the source meshes."
        )

    smoothed = _smooth_seam_band(merged, plan.up, plan.body_cut_z, plan.blend_width)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        merged.export(str(output_path))
    except Exception as exc:
        raise MergeError(f"Could not write the merged GLB {output_path}: {exc}") from exc

    print(
        f"Seam band: smoothed {smoothed} vertices within {plan.blend_width:.4f} of the cut plane.",
        file=sys.stderr,
    )
    bounds = merged.bounds
    return MergeReport(
        backend=BACKEND_PYTHON,
        output=output_path,
        vertices=int(len(merged.vertices)),
        faces=int(len(merged.faces)),
        bounds_min=(float(bounds[0][0]), float(bounds[0][1]), float(bounds[0][2])),
        bounds_max=(float(bounds[1][0]), float(bounds[1][1]), float(bounds[1][2])),
        repair_path=repair_path,
        body_cut_fraction=plan.body_cut_fraction,
        head_cut_fraction=plan.head_cut_fraction,
        scale_anchor_fraction=plan.scale_anchor_fraction,
        scale_factor=plan.scale,
        scale_source=plan.scale_source,
        auto_scale=plan.auto_scale,
        head_scale_multiplier=plan.head_scale_multiplier,
        neck_scale=plan.neck_scale,
        neck_widths=plan.neck_widths,
        head_region_heights=plan.head_region_heights,
        skull_widths=plan.skull_widths,
        body_cut_z=plan.body_cut_z,
        head_cut_z=plan.head_cut_z,
        chin_onset_fraction=plan.chin_onset_fraction,
        taper_ratio=plan.taper_ratio,
    )


# -- Blender backend -------------------------------------------------------------------------
def _preclean_for_blender(body_path: Path, head_path: Path, workdir: Path) -> tuple[Path, Path]:
    """Write watertight, single-component copies of both meshes for the Blender backend.

    Blender's exact boolean passes Hunyuan3D's non-manifold edges and holes straight into the
    merged mesh (thousands of boundary edges, seen as see-through patches), so when trimesh and
    pymeshfix are importable each mesh is reduced to its largest component, repaired, and polished
    for pits/spikes and marching-cubes stair-stepping first -- the same cleanup the pure-Python
    backend relies on. Without them the originals are returned and the script's own bmesh
    weld/normal clean is all that runs.
    """
    try:
        import trimesh
        import pymeshfix  # noqa: F401
    except ImportError:
        print("Blender pre-clean skipped: trimesh/pymeshfix are not installed; the merge may keep "
              "non-manifold patches.", file=sys.stderr)
        return body_path, head_path
    cleaned = []
    for label, source in (("Body", body_path), ("Head", head_path)):
        try:
            mesh = _keep_largest_component(trimesh.load(str(source), force="mesh"), label)
            mesh = _repair_pymeshfix(mesh)
            mesh = _clean_pits_and_spikes(mesh, label=label)
            target = workdir / f"{label.lower()}_clean.glb"
            mesh.export(str(target))
        except Exception as exc:  # repair is an improvement, never a reason to fail the merge
            print(f"Blender pre-clean of the {label.lower()} mesh failed ({exc}); using the original.",
                  file=sys.stderr)
            cleaned.append(source)
        else:
            cleaned.append(target)
    return cleaned[0], cleaned[1]


def merge_blender(
    body_path: Path,
    head_path: Path,
    output_path: Path,
    blender_exe: Path,
    body_cut_height: Optional[float] = None,
    head_cut_height: Optional[float] = None,
    blend_radius: float = DEFAULT_BLEND_RADIUS_FRACTION,
    timeout_secs: int = MERGE_TIMEOUT_SECS,
    head_scale_multiplier: float = 1.0,
) -> MergeReport:
    """Run the headless Blender script and parse its report; fails loudly on any problem."""
    import tempfile

    script = blender_script_path()
    with tempfile.TemporaryDirectory(prefix="eidolon_merge_") as workdir:
        body_in, head_in = _preclean_for_blender(body_path, head_path, Path(workdir))
        cmd = [
            str(blender_exe), "--background", "--factory-startup",
            "--python", str(script), "--",
            "--body", str(body_in), "--head", str(head_in), "--output", str(output_path),
            "--blend-radius", f"{blend_radius:g}",
            "--head-scale-multiplier", f"{head_scale_multiplier:g}",
        ]
        if body_cut_height is not None:
            cmd += ["--body-cut-height", f"{body_cut_height:g}"]
        if head_cut_height is not None:
            cmd += ["--head-cut-height", f"{head_cut_height:g}"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_secs)
        except subprocess.TimeoutExpired as exc:
            raise MergeError(f"Blender timed out after {timeout_secs // 60} minutes while merging.") from exc
        except OSError as exc:
            raise MergeError(f"Could not run Blender ({blender_exe}): {exc}") from exc

    report_line = next((line for line in proc.stdout.splitlines() if REPORT_MARKER in line), None)
    if proc.returncode != 0 or report_line is None:
        detail = (proc.stderr or proc.stdout or "").strip()[-1200:]
        raise MergeError(f"The Blender merge failed (exit code {proc.returncode}). {detail}")
    try:
        data = json.loads(report_line.split(REPORT_MARKER, 1)[1])
    except json.JSONDecodeError as exc:
        raise MergeError(f"Blender reported an unreadable merge summary: {exc}") from exc

    def pair(key: str) -> Optional[tuple[float, float]]:
        value = data.get(key)
        return (float(value[0]), float(value[1])) if value else None

    neck_scale = data.get("neck_scale")
    auto_scale = data.get("auto_scale")
    multiplier = data.get("head_scale_multiplier")
    return MergeReport(
        backend=BACKEND_BLENDER,
        output=Path(data["output"]),
        vertices=int(data["vertices"]),
        faces=int(data["faces"]),
        bounds_min=tuple(float(v) for v in data["bounds_min"]),
        bounds_max=tuple(float(v) for v in data["bounds_max"]),
        body_cut_fraction=data.get("body_cut_fraction"),
        head_cut_fraction=data.get("head_cut_fraction"),
        scale_anchor_fraction=(float(data["scale_anchor_fraction"])
                               if data.get("scale_anchor_fraction") is not None else None),
        scale_factor=data.get("scale_factor"),
        scale_source=data.get("scale_source", ""),
        auto_scale=float(auto_scale) if auto_scale is not None else None,
        head_scale_multiplier=float(multiplier) if multiplier is not None else None,
        neck_scale=float(neck_scale) if neck_scale is not None else None,
        neck_widths=pair("neck_widths"),
        head_region_heights=pair("head_region_heights"),
        skull_widths=pair("skull_widths"),
        body_cut_z=data.get("body_cut_z"),
        head_cut_z=data.get("head_cut_z"),
        chin_onset_fraction=data.get("chin_onset_fraction"),
        taper_ratio=pair("taper_ratio"),
    )


# -- dispatcher -------------------------------------------------------------------------------
def merge_body_and_head(
    body_path: Union[str, Path],
    head_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    *,
    backend: str = "auto",
    force_python: bool = False,
    body_cut_height: Optional[float] = None,
    head_cut_height: Optional[float] = None,
    blend_radius: Optional[float] = None,
    head_scale_multiplier: float = 1.0,
    blender_path: Optional[Union[str, Path]] = None,
    timeout_secs: int = MERGE_TIMEOUT_SECS,
    cut_height: Optional[float] = None,  # deprecated alias for body_cut_height
) -> MergeReport:
    """Merge one head GLB onto one body GLB with the best available backend.

    ``backend`` is ``"auto"`` (Blender when installed, pure Python otherwise), ``"blender"`` or
    ``"python"``; ``force_python`` always wins and selects the pure-Python backend. The report
    says which backend actually ran. Raises MergeError on any failure -- the merge is never
    silently skipped.

    ``body_cut_height`` / ``head_cut_height`` are explicit cut-plane fractions of each mesh's
    height; None auto-detects each mesh's own neck pinch. ``head_scale_multiplier`` multiplies the
    auto-computed head scale factor to dial proportions without changing the alignment math.
    ``cut_height`` is a deprecated alias for ``body_cut_height``.
    """
    if backend not in ("auto",) + BACKENDS:
        raise MergeError(f"unknown backend {backend!r}; expected 'auto', 'blender' or 'python'")
    body_path, head_path = Path(body_path), Path(head_path)
    for label, path in (("body", body_path), ("head", head_path)):
        if not path.is_file():
            raise MergeError(f"The {label} mesh was not found: {path}")

    force = force_python or backend == BACKEND_PYTHON
    selected, blender_exe = select_backend(force_python=force, blender_path=blender_path)
    if backend == BACKEND_BLENDER and selected == BACKEND_PYTHON:
        print("Warning: Blender was requested but blender.exe was not found; falling back to the pure-Python merge.", file=sys.stderr)

    if body_cut_height is None and cut_height is not None:
        body_cut_height = cut_height
    radius = DEFAULT_BLEND_RADIUS_FRACTION if blend_radius is None else float(blend_radius)
    output_path = resolve_output(body_path, output, backend_tag=selected)
    detail = f" ({blender_exe})" if selected == BACKEND_BLENDER else ""
    print(f"Merge backend: {selected}{detail}")
    print(f"Body : {body_path}\nHead : {head_path}\nOut  : {output_path}", file=sys.stderr)

    if selected == BACKEND_BLENDER:
        assert blender_exe is not None
        report = merge_blender(body_path, head_path, output_path, blender_exe, body_cut_height,
                               head_cut_height, radius, timeout_secs,
                               head_scale_multiplier=head_scale_multiplier)
    else:
        report = merge_python(body_path, head_path, output_path, body_cut_height, head_cut_height,
                              radius, head_scale_multiplier=head_scale_multiplier)
    _verify_single_mesh_output(report.output)
    return report


# -- standalone CLI ------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Graft the high-octree head mesh onto the full-body mesh (Blender when installed, pure Python otherwise).",
    )
    ap.add_argument("--body", type=Path, required=True, help="full-body GLB from pass 1")
    ap.add_argument("--head", type=Path, required=True, help="high-octree head GLB from pass 2")
    ap.add_argument("--output", type=Path, help="merged GLB path (default: <body dir>/<prefix>_merged_<backend>_<counter>.glb)")
    ap.add_argument("--body-cut-height", type=float, default=None,
                    help=f"body neck cut plane as a fraction of body height from the feet "
                         f"(default: auto-detect the neck pinch in the top 20%%, fallback {DEFAULT_BODY_CUT_HEIGHT_FRACTION})")
    ap.add_argument("--head-cut-height", type=float, default=None,
                    help=f"head mid-neck cut plane as a fraction of head height from its bottom "
                         f"(default: auto-detect the neck pinch below the chin, fallback {DEFAULT_HEAD_CUT_HEIGHT_FRACTION})")
    ap.add_argument("--cut-height", type=float, default=None,
                    help="deprecated alias for --body-cut-height")
    ap.add_argument("--blend-radius", type=float, default=None,
                    help=f"seam smoothing band half-width as a fraction of body height "
                         f"(default {DEFAULT_BLEND_RADIUS_FRACTION}); the neck embed depth is the "
                         f"fixed small DEFAULT_EMBED_FRACTION ({DEFAULT_EMBED_FRACTION})")
    ap.add_argument("--head-scale-multiplier", type=float, default=1.0,
                    help="multiply the auto-computed head scale factor to dial proportions precisely "
                         "(default 1.0); the auto-alignment math is unchanged and both the raw ratio "
                         "and the applied factor are reported")
    ap.add_argument("--force-python-merge", action="store_true",
                    help="use the pure-Python trimesh/manifold3d backend even when Blender is installed")
    ap.add_argument("--blender", type=Path, default=None,
                    help="explicit blender.exe path (overrides auto-detection)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    for label, path in (("body", args.body), ("head", args.head)):
        if not path.is_file():
            print(f"The {label} mesh was not found: {path}", file=sys.stderr)
            return 2
    body_cut = args.body_cut_height if args.body_cut_height is not None else args.cut_height
    try:
        report = merge_body_and_head(
            args.body, args.head, output=args.output,
            backend="python" if args.force_python_merge else "auto",
            body_cut_height=body_cut, head_cut_height=args.head_cut_height,
            blend_radius=args.blend_radius, head_scale_multiplier=args.head_scale_multiplier,
            blender_path=args.blender,
        )
    except MergeError as exc:
        print(f"Merge failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report.as_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
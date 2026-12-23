"""Editable 3-view OpenPose skeleton: data model, editing constraints and PNG export.

The skeleton is one dictionary of normalized keypoints (0..1 inside a panel). Each joint stores
``[x, y, z]``: the front panel shows ``(x, y)``, the back panel mirrors it as ``(1 - x, y)`` and the
side panel shows ``(z, y)`` with the face pointing toward 0. Because ``y`` is stored once, the height
of a joint is the same in all three views by construction.

Everything here is Pillow and plain Python (CPU only). The baseline comes from the bundled
``generate_openpose_3view.py`` and the PNG is drawn with that script's palette, limb list and
line widths, so an unedited skeleton renders exactly like the script's own output.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

from PIL import Image, ImageDraw

from ..paths import assets_path
from .orchestrator import WIREFRAME_SCRIPT
from .prompts import DEFAULT_CANVAS, PoseParams

SAFE_MIN, SAFE_MAX = 0.02, 0.98
VIEWS = ("front", "side", "back")
HEAD_TOP = "head_top"  # not part of OpenPose: it only sizes the head crop box, so it is never drawn into the PNG
JOINTS = (
    "nose", "neck", "r_shoulder", "l_shoulder", "r_elbow", "l_elbow", "r_wrist", "l_wrist",
    "r_hip", "l_hip", "r_knee", "l_knee", "r_ankle", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear",
)
POINTS = JOINTS + (HEAD_TOP,)
MIRROR = {
    **{f"r_{n}": f"l_{n}" for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "eye", "ear")},
    **{f"l_{n}": f"r_{n}" for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "eye", "ear")},
}
CENTRAL = ("nose", "neck")  # stay on the centerline while symmetry is on
_SIDE_ONLY_LEFT = {n for n in JOINTS if not n.startswith("r_")}
VIEW_JOINTS = {  # what each panel shows (the generator hides the right limbs in profile and the face from behind)
    "front": POINTS,
    "side": tuple(n for n in POINTS if n in _SIDE_ONLY_LEFT or n == HEAD_TOP),
    "back": tuple(n for n in POINTS if n not in ("nose", "r_eye", "l_eye")),
}
POSE_PRESETS = {"a_pose": "A-Pose", "t_pose": "T-Pose", "heroic": "Heroic / Relaxed"}
FORMAT_VERSION = 1
_MODULE_NAME = "eidolon_openpose_3view"


@dataclass(frozen=True)
class KibbeType:
    """One Kibbe body type read as skeleton proportions.

    The six body values replace the matching sliders; the last three reshape the baseline: shoulder_drop
    moves the shoulders down (+, sloped) or up (-, square) in normalized y, arm_length scales both arm
    segments, and leg_lift raises the hips (+, longer legs) in normalized y.
    """

    label: str
    family: str
    summary: str
    height_scale: float
    head_count: float
    shoulder_width: float
    hip_width: float
    stance_width: float
    elbow_flare: float
    shoulder_drop: float = 0.0
    arm_length: float = 1.0
    leg_lift: float = 0.0


KIBBE: dict[str, KibbeType] = {
    "D": KibbeType("Dramatic (D)", "Dramatic", "Long, narrow, sharp frame; straight narrow-to-average shoulders, long limbs.",
                   1.04, 8.0, 0.92, 0.85, 0.90, 0.00, -0.006, 1.05, 0.010),
    "SD": KibbeType("Soft Dramatic (SD)", "Dramatic", "Long, angular frame with a strong vertical line; sharp or slightly tapered shoulders.",
                    1.03, 8.0, 1.00, 0.92, 0.95, 0.05, 0.004, 1.04, 0.008),
    "N": KibbeType("Natural (N)", "Natural", "Balanced-to-long vertical line, blunt bones, straight or slightly broad shoulders, open upper torso.",
                   1.00, 7.5, 1.12, 1.02, 1.05, 0.10, 0.0, 1.0, 0.0),
    "FN": KibbeType("Flamboyant Natural (FN)", "Natural", "Large, elongated, angular-to-blunt frame; broad straight shoulders, long limbs, sturdy joints.",
                    1.04, 8.0, 1.25, 1.00, 1.10, 0.12, -0.008, 1.05, 0.010),
    "SN": KibbeType("Soft Natural (SN)", "Natural", "Moderate-to-small vertical line, slightly wide blunt bones, shorter limbs than an FN.",
                    0.92, 7.0, 1.08, 1.05, 1.00, 0.10, 0.004, 0.97, -0.005),
    "C": KibbeType("Classic (C)", "Classic", "Symmetrical, evenly proportioned frame: moderate vertical line, even shoulders, balanced limbs.",
                   0.98, 7.5, 1.00, 1.00, 1.00, 0.05, 0.0, 1.0, 0.0),
    "DC": KibbeType("Dramatic Classic (DC)", "Classic", "Balanced frame with a Yang undercurrent: slightly square, crisp shoulders and a slightly longer line.",
                    1.01, 7.5, 1.04, 0.96, 1.00, 0.03, -0.005, 1.02, 0.004),
    "SC": KibbeType("Soft Classic (SC)", "Classic", "Balanced frame with a Yin undercurrent: smaller, more delicate bones and gently sloped shoulders.",
                    0.95, 7.0, 0.94, 0.98, 1.00, 0.07, 0.008, 0.98, 0.0),
    "G": KibbeType("Gamine (G)", "Gamine", "Small, petite frame mixing opposites: slightly square shoulders on a compact height with delicate limbs.",
                   0.82, 6.5, 0.98, 0.92, 0.90, 0.05, -0.004, 0.97, 0.0),
    "FG": KibbeType("Flamboyant Gamine (FG)", "Gamine", "Compact, crisp and boxy: broad straight shoulders for the height, long-looking limbs, angular joints.",
                    0.80, 6.5, 1.12, 0.92, 0.95, 0.10, -0.008, 1.04, 0.015),
    "SG": KibbeType("Soft Gamine (SG)", "Gamine", "Very petite and delicate: narrower, slightly sloped or softly squared shoulders, small hands and feet.",
                    0.78, 6.5, 0.88, 0.95, 0.90, 0.08, 0.006, 0.95, 0.0),
    "TR": KibbeType("Theatrical Romantic (TR)", "Romantic", "Small, delicate, rounded bones with a crisp edge: narrow, slightly tapered shoulders, petite and trim.",
                    0.85, 7.0, 0.85, 0.90, 0.88, 0.05, 0.006, 0.97, 0.0),
    "R": KibbeType("Romantic (R)", "Romantic", "Small, softly rounded frame: narrow sloped shoulders, small smooth joints, short-to-moderate line.",
                   0.84, 7.0, 0.82, 0.95, 0.85, 0.08, 0.010, 0.95, 0.0),
}


class SkeletonError(ValueError):
    pass


def frame_params(key: str, current: PoseParams) -> PoseParams:
    """The body parameters a Kibbe type stands for; an empty key is the neutral frame at the current height."""
    if not key:
        return PoseParams(height_scale=current.height_scale, head_count=current.head_count)
    k = KIBBE[key]
    return replace(current, height_scale=k.height_scale, head_count=k.head_count, shoulder_width=k.shoulder_width,
                   hip_width=k.hip_width, stance_width=k.stance_width, elbow_flare=k.elbow_flare)


def label(name: str) -> str:
    """``l_shoulder`` -> ``L_Shoulder``."""
    return "_".join(part.capitalize() for part in name.split("_"))


def load_generator() -> ModuleType:
    module = sys.modules.get(_MODULE_NAME)
    if module is not None:
        return module
    path = assets_path(*WIREFRAME_SCRIPT.parts)
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"The wireframe generator is missing: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module  # dataclasses resolves string annotations through sys.modules
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(_MODULE_NAME, None)
        raise
    return module


def _clamp(value: float) -> float:
    return max(SAFE_MIN, min(SAFE_MAX, value))


def _clamp_param(name: str, value: float) -> float:
    lo, hi = PoseParams.RANGES[name]
    return max(lo, min(hi, value))


# -- baseline ----------------------------------------------------------------------------------
def _preset_params(params: PoseParams, preset: str) -> PoseParams:
    if preset != "heroic":
        return params
    return replace(
        params,
        shoulder_width=_clamp_param("shoulder_width", params.shoulder_width * 1.12),
        stance_width=_clamp_param("stance_width", params.stance_width * 1.10),
        elbow_flare=_clamp_param("elbow_flare", params.elbow_flare + 0.25),
    )


def _t_pose(points: dict[str, list[float]], panel_w: float, height: float) -> None:
    """Arms straight out sideways, foreshortened so the wrists stay inside the panel."""
    for side, sign in (("l", 1.0), ("r", -1.0)):
        sh, el, wr = points[f"{side}_shoulder"], points[f"{side}_elbow"], points[f"{side}_wrist"]
        upper = math.hypot((el[0] - sh[0]) * panel_w, (el[1] - sh[1]) * height)
        fore = math.hypot((wr[0] - el[0]) * panel_w, (wr[1] - el[1]) * height)
        reach = (SAFE_MAX - 0.01 - 0.5) * panel_w - abs(sh[0] - 0.5) * panel_w
        fit = max(0.0, min(1.0, reach / (upper + fore)))
        el[0] = sh[0] + sign * upper * fit / panel_w
        wr[0] = el[0] + sign * fore * fit / panel_w
        el[1] = wr[1] = sh[1]
        el[2] = wr[2] = sh[2]


def _heroic_posture(points: dict[str, list[float]]) -> None:
    """Chest out, hips slightly back, head up: depth shifts in the side view only (toward 0 is forward)."""
    for name, dz in (("neck", -0.008), ("l_shoulder", -0.012), ("l_hip", 0.006), ("nose", -0.010),
                     ("l_eye", -0.010), ("l_ear", -0.008)):
        points[name][2] += dz
        if name in MIRROR:
            points[MIRROR[name]][2] += dz


def _apply_frame(points: dict[str, list[float]], key: str) -> None:
    """Shoulder slope, arm length and leg length of a Kibbe type, on top of the parametric baseline."""
    k = KIBBE[key]
    for side in ("l", "r"):
        sh, el, wr = points[f"{side}_shoulder"], points[f"{side}_elbow"], points[f"{side}_wrist"]
        upper = [el[i] - sh[i] for i in range(3)]
        fore = [wr[i] - el[i] for i in range(3)]
        sh[1] += k.shoulder_drop
        for i in range(3):  # the arm hangs from the moved shoulder; both segments scale together
            el[i] = sh[i] + upper[i] * k.arm_length
            wr[i] = el[i] + fore[i] * k.arm_length
        hip, knee, ankle = points[f"{side}_hip"], points[f"{side}_knee"], points[f"{side}_ankle"]
        knee_fraction = (knee[1] - hip[1]) / (ankle[1] - hip[1])
        hip[1] -= k.leg_lift
        knee[1] = hip[1] + knee_fraction * (ankle[1] - hip[1])


def _baseline(params: PoseParams, preset: str, frame: str = "") -> tuple[dict[str, list[float]], float]:
    """Normalized joints for ``params`` straight from the parametric generator, plus the ground line."""
    if preset not in POSE_PRESETS:
        raise SkeletonError(f"unknown pose preset {preset!r}; available: {sorted(POSE_PRESETS)}")
    if frame and frame not in KIBBE:
        raise SkeletonError(f"unknown Kibbe type {frame!r}; available: {sorted(KIBBE)}")
    gen = load_generator()
    cfg = gen.PoseConfig(**_preset_params(params, preset).to_dict())
    cfg.validate()
    anchors = gen.compute_anchors(cfg)
    views = gen.build_skeletons(cfg, anchors)
    pw, height, side_x1 = float(gen.PANEL_WIDTH), float(gen.HEIGHT), gen.PANEL_BOUNDS["side"][0]
    points: dict[str, list[float]] = {}
    for name in JOINTS:
        fx, fy = views["front"][name]
        side = views["side"].get(name) or views["side"][MIRROR[name]]  # the profile only draws the left limbs
        points[name] = [fx / pw, fy / height, (side[0] - side_x1) / pw]
    points[HEAD_TOP] = [0.5, anchors.head_top_y / height, 0.5]
    if frame:
        _apply_frame(points, frame)
    if preset == "t_pose":
        _t_pose(points, pw, height)
    elif preset == "heroic":
        _heroic_posture(points)
    for p in points.values():
        p[:] = [_clamp(v) for v in p]
    return points, anchors.ground_y / height


@dataclass
class Skeleton:
    points: dict[str, list[float]]
    params: PoseParams
    preset: str = "a_pose"
    ground: float = 0.0
    frame: str = ""  # Kibbe type key, empty for the neutral frame

    # -- construction --------------------------------------------------------------------------
    @classmethod
    def from_params(cls, params: PoseParams, preset: str = "a_pose", frame: str = "") -> "Skeleton":
        points, ground = _baseline(params, preset, frame)
        return cls(points, replace(params), preset, ground, frame)

    def copy(self) -> "Skeleton":
        return Skeleton({k: list(v) for k, v in self.points.items()}, replace(self.params), self.preset, self.ground, self.frame)

    def reset(self, params: Optional[PoseParams] = None, preset: Optional[str] = None, frame: Optional[str] = None) -> None:
        """Snap every joint back to the math-driven baseline (optionally for new parameters, preset or Kibbe type)."""
        fresh = Skeleton.from_params(params or self.params, preset or self.preset, self.frame if frame is None else frame)
        self.points, self.params, self.preset, self.ground, self.frame = (
            fresh.points, fresh.params, fresh.preset, fresh.ground, fresh.frame)

    def retarget(self, params: PoseParams, frame: Optional[str] = None) -> None:
        """Follow new proportions while keeping manual edits: every joint moves by the baseline's own shift."""
        frame = self.frame if frame is None else frame
        if params == self.params and frame == self.frame:
            return
        old, _ = _baseline(self.params, self.preset, self.frame)
        new, ground = _baseline(params, self.preset, frame)
        for name, p in self.points.items():
            p[:] = [_clamp(v + new[name][i] - old[name][i]) for i, v in enumerate(p)]
        self.params, self.ground, self.frame = replace(params), ground, frame

    # -- editing -------------------------------------------------------------------------------
    def view_points(self, view: str) -> dict[str, tuple[float, float]]:
        """Panel-local ``(x, y)`` of every joint the panel shows."""
        out = {}
        for name in VIEW_JOINTS[view]:
            x, y, z = self.points[name]
            out[name] = ({"front": x, "back": 1.0 - x, "side": z}[view], y)
        return out

    def move(self, name: str, view: str, nx: float, ny: float, symmetry: bool = True) -> None:
        """Drag ``name`` to panel-local ``(nx, ny)`` in ``view``; height is shared by all views."""
        if view not in VIEWS or name not in VIEW_JOINTS[view]:
            raise SkeletonError(f"{name!r} is not shown in the {view} view")
        nx, ny = _clamp(nx), _clamp(ny)
        partner = MIRROR.get(name) if symmetry else None
        for joint in (name, partner):
            if joint:
                self.points[joint][1] = ny
        if name == HEAD_TOP:
            return
        if view == "side":
            for joint in (name, partner):
                if joint:
                    self.points[joint][2] = nx
            return
        x = nx if view == "front" else 1.0 - nx
        self.points[name][0] = x
        if partner:
            self.points[partner][0] = 1.0 - x
        elif symmetry and name in CENTRAL:
            self.points[name][0] = 0.5

    # -- persistence ---------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": FORMAT_VERSION,
            "settings": {**self.params.to_dict(), "preset": self.preset, "frame": self.frame},
            "keypoints": {n: {"x": round(p[0], 6), "y": round(p[1], 6), "z": round(p[2], 6)} for n, p in self.points.items()},
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Skeleton":
        if not isinstance(data, dict) or not isinstance(data.get("keypoints"), dict):
            raise SkeletonError("not a skeleton file: it has no keypoints")
        settings = data.get("settings") or {}
        if not isinstance(settings, dict):
            raise SkeletonError("the skeleton settings must be an object")
        try:
            params = PoseParams.from_dict(settings)
        except (TypeError, ValueError) as exc:
            raise SkeletonError(f"the skeleton settings are not numbers: {exc}") from exc
        preset = settings.get("preset", "a_pose")
        if preset not in POSE_PRESETS:
            raise SkeletonError(f"unknown pose preset {preset!r}; available: {sorted(POSE_PRESETS)}")
        frame = settings.get("frame", "")
        if frame and frame not in KIBBE:
            raise SkeletonError(f"unknown Kibbe type {frame!r}; available: {sorted(KIBBE)}")
        points: dict[str, list[float]] = {}
        for name in POINTS:
            raw = data["keypoints"].get(name)
            if not isinstance(raw, dict):
                raise SkeletonError(f"keypoint {name!r} is missing")
            try:
                values = [float(raw[axis]) for axis in "xyz"]
            except (KeyError, TypeError, ValueError) as exc:
                raise SkeletonError(f"keypoint {name!r} needs numeric x, y and z") from exc
            if not all(math.isfinite(v) for v in values):
                raise SkeletonError(f"keypoint {name!r} has a value that is not finite")
            points[name] = [_clamp(v) for v in values]
        return cls(points, params, preset, _baseline(params, preset, frame)[1], frame)


def measurements(sk: Skeleton) -> dict[str, float]:
    """Proportions read off the joints as they are now: sizes are fractions of the figure's height."""
    gen = load_generator()
    pw, height = float(gen.PANEL_WIDTH), float(gen.HEIGHT)
    p = sk.points
    figure = max(1.0, (sk.ground - p[HEAD_TOP][1]) * height)

    def width(a: str, b: str) -> float:
        return abs(p[a][0] - p[b][0]) * pw / figure

    def limb(*chain: str) -> float:
        return sum(math.hypot((p[a][0] - p[b][0]) * pw, (p[a][1] - p[b][1]) * height) for a, b in zip(chain, chain[1:])) / figure

    shoulders, hips = width("l_shoulder", "r_shoulder"), width("l_hip", "r_hip")
    hip_y = (p["l_hip"][1] + p["r_hip"][1]) / 2
    return {
        "height": figure / height,  # of the canvas
        "shoulders": shoulders,
        "hips": hips,
        "shoulder_hip_ratio": shoulders / max(hips, 1e-6),
        "legs": (sk.ground - hip_y) * height / figure,
        "arms": (limb("l_shoulder", "l_elbow", "l_wrist") + limb("r_shoulder", "r_elbow", "r_wrist")) / 2,
    }


# -- export ------------------------------------------------------------------------------------
def _panel_pixels(sk: Skeleton, view: str, panel_w: float, height: float) -> dict[str, Optional[tuple[float, float]]]:
    index = VIEWS.index(view)
    shown = sk.view_points(view)
    return {n: (index * panel_w + shown[n][0] * panel_w, shown[n][1] * height) if n in shown else None for n in JOINTS}


def render_png(sk: Skeleton, size: tuple[int, int] = DEFAULT_CANVAS) -> Image.Image:
    """The black-background front | side | back OpenPose strip at ``size`` (lines scale with the width)."""
    gen = load_generator()
    w, h = size
    scale = w / gen.WIDTH
    cfg = gen.PoseConfig(**sk.params.to_dict())
    line_w, radius = max(1, round(cfg.line_width * scale)), max(1, round(cfg.joint_radius * scale))
    image = Image.new("RGB", (w, h), cfg.background)
    draw = ImageDraw.Draw(image)
    panel_w = w / 3
    if cfg.draw_ground_line:
        for i in range(3):
            gy = sk.ground * h
            draw.line([(i * panel_w + 8 * scale, gy), ((i + 1) * panel_w - 8 * scale, gy)], fill=(64, 64, 64), width=max(1, round(2 * scale)))
    for view in VIEWS:
        pts = _panel_pixels(sk, view, panel_w, h)
        for joint_a, joint_b, color_key in gen.LIMBS:
            gen.draw_limb(draw, pts.get(joint_a), pts.get(joint_b), gen.COLORS[color_key], line_w)
        for name in gen.JOINT_NAMES:
            gen.draw_joint(draw, pts.get(name), radius)
    return image


def build_meta(sk: Skeleton) -> dict[str, Any]:
    """The ``wireframe_meta.json`` the head crops need, derived from the edited joints (1536x1024 space)."""
    gen = load_generator()
    cfg = gen.PoseConfig(**sk.params.to_dict())
    pw, height = float(gen.PANEL_WIDTH), float(gen.HEIGHT)
    pts = sk.points

    def mean_y(a: str, b: str) -> float:
        return (pts[a][1] + pts[b][1]) / 2 * height

    def half_width(a: str, b: str) -> float:
        return abs(pts[a][0] - pts[b][0]) / 2 * pw

    ground_y, head_top_y = sk.ground * height, pts[HEAD_TOP][1] * height
    figure = max(1.0, ground_y - head_top_y)
    landmark = {
        "eye": mean_y("r_eye", "l_eye"), "ear": mean_y("r_ear", "l_ear"), "nose": pts["nose"][1] * height,
        "neck": pts["neck"][1] * height, "shoulder": mean_y("r_shoulder", "l_shoulder"),
        "elbow": mean_y("r_elbow", "l_elbow"), "wrist": mean_y("r_wrist", "l_wrist"),
        "hip": mean_y("r_hip", "l_hip"), "knee": mean_y("r_knee", "l_knee"), "ankle": mean_y("r_ankle", "l_ankle"),
    }
    anchors = gen.Anchors(
        height_px=figure, head_unit_px=figure / cfg.head_count, ground_y=ground_y, head_top_y=head_top_y,
        neck_y=landmark["neck"], shoulder_y=landmark["shoulder"], hip_y=landmark["hip"], knee_y=landmark["knee"],
        ankle_y=landmark["ankle"], shoulder_half=half_width("r_shoulder", "l_shoulder"),
        hip_half=half_width("r_hip", "l_hip"), ankle_half=half_width("r_ankle", "l_ankle"), landmark_y=landmark,
    )
    skeletons = {view: _panel_pixels(sk, view, pw, height) for view in VIEWS}
    return gen.build_meta(cfg, anchors, skeletons)


def write_wireframe(sk: Skeleton, size: tuple[int, int], input_dir: Path) -> tuple[Path, Path]:
    """Write the strip and its meta into the ComfyUI input folder, named like the orchestrator's own."""
    input_dir.mkdir(parents=True, exist_ok=True)
    strip = input_dir / f"3view_wireframe_{size[0]}x{size[1]}.png"
    meta = input_dir / "wireframe_meta.json"
    render_png(sk, size).save(strip, "PNG")
    meta.write_text(json.dumps(build_meta(sk), indent=2), encoding="utf-8")
    return strip, meta

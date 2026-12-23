#!/usr/bin/env python3
"""
generate_openpose_3view.py — parametric 3-view OpenPose wireframe generator.

Renders a 1536x1024 strip composed of three 512x1024 panels:

    [ FRONT | SIDE (left profile) | BACK ]

using the classic OpenPose BODY_25 / COCO-18 limb palette (same colors as the
legacy ``generate_openpose_strip.py``). Pure Python + Pillow, no other deps.

Semantic body parameters
------------------------
    height_scale    float  0.50 .. 1.05   figure height relative to a reference
                                          height of 90% of canvas height (so a
                                          value up to 1.05 still fits on canvas)
    head_count      float  e.g. 5.0 child, 6.8 petite woman, 7.8 heroic male
                                          drives canonical body proportions
                                          (interpolated child<->adult tables)
    shoulder_width  float  multiplier on the base shoulder half-width
    hip_width       float  multiplier on the base hip half-width
    stance_width    float  multiplier on ankle spacing
    elbow_flare     float  subtle posture adjustment: pushes elbows/wrists
                           outward (-0.5 .. 1.5, 0 = neutral)

All three views are anchored to the *exact same* ground_y baseline and the same
head / neck / shoulder / hip / knee / ankle heights (computed once, shared),
so Hunyuan3D-2mv multi-view fusion stays aligned.

Sidecar metadata
----------------
A ``wireframe_meta.json`` is written next to the PNG containing:
  * resolved config,
  * shared vertical anchors (ground_y, head_top_y, shoulder_y, hip_y, ...),
  * per-panel Head/Neck/Collarbone crop bounding boxes [x1, y1, x2, y2]
    (top ~22% of character height, never cropping above mid-collarbone),
  * every joint coordinate per panel (for alignment QA).

Usage
-----
    python generate_openpose_3view.py --preset heroic_male
    python generate_openpose_3view.py --config body.json --out strip.png
    python generate_openpose_3view.py --head-count 6.8 --shoulder-width 0.9 \
        --hip-width 1.1 --stance-width 0.85 --elbow-flare 0.1

Precedence (later wins): built-in defaults < --preset < config file < CLI flags.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

# --------------------------------------------------------------------------
# Canvas / layout constants
# --------------------------------------------------------------------------

WIDTH, HEIGHT = 1536, 1024
PANEL_WIDTH = WIDTH // 3                      # 512
PANEL_CENTERS = {"front": 256, "side": 768, "back": 1280}
PANEL_BOUNDS = {                              # [x1, y1, x2, y2] per panel
    "front": [0, 0, PANEL_WIDTH, HEIGHT],
    "side": [PANEL_WIDTH, 0, 2 * PANEL_WIDTH, HEIGHT],
    "back": [2 * PANEL_WIDTH, 0, 3 * PANEL_WIDTH, HEIGHT],
}
VIEW_ORDER = ["front", "side", "back"]

# Reference figure height: 90% of canvas. height_scale multiplies this, so the
# documented maximum (1.05) still keeps the whole figure on-canvas above
# ground_y for the default ground margin.
REFERENCE_HEIGHT = int(round(HEIGHT * 0.90))  # 922 px

DEFAULT_OUT = (Path(__file__).resolve().parent.parent
               / "ComfyUI" / "input" / "3view_wireframe_1536x1024.png")
DEFAULT_META_NAME = "wireframe_meta.json"

# --------------------------------------------------------------------------
# OpenPose BODY_25 / COCO-18 palette (identical to the legacy strip script)
# --------------------------------------------------------------------------

COLORS = {
    "neck_r_shoulder": (255, 0, 0),
    "neck_l_shoulder": (255, 85, 0),
    "r_upper_arm": (255, 170, 0),
    "r_forearm": (255, 255, 0),
    "l_upper_arm": (170, 255, 0),
    "l_forearm": (85, 255, 0),
    "neck_r_hip": (0, 255, 0),
    "r_thigh": (0, 255, 85),
    "r_calf": (0, 255, 170),
    "neck_l_hip": (0, 255, 255),
    "l_thigh": (0, 170, 255),
    "l_calf": (0, 85, 255),
    "neck_nose": (0, 0, 255),
    "r_eye": (85, 0, 255),
    "r_ear": (170, 0, 255),
    "l_eye": (255, 0, 255),
    "l_ear": (255, 0, 170),
}

JOINT_COLOR = (255, 255, 255)

# (joint_a, joint_b, color_key) — OpenPose BODY_25 body/face edges.
LIMBS = [
    ("neck", "r_shoulder", "neck_r_shoulder"),
    ("neck", "l_shoulder", "neck_l_shoulder"),
    ("r_shoulder", "r_elbow", "r_upper_arm"),
    ("r_elbow", "r_wrist", "r_forearm"),
    ("l_shoulder", "l_elbow", "l_upper_arm"),
    ("l_elbow", "l_wrist", "l_forearm"),
    ("neck", "r_hip", "neck_r_hip"),
    ("r_hip", "r_knee", "r_thigh"),
    ("r_knee", "r_ankle", "r_calf"),
    ("neck", "l_hip", "neck_l_hip"),
    ("l_hip", "l_knee", "l_thigh"),
    ("l_knee", "l_ankle", "l_calf"),
    ("neck", "nose", "neck_nose"),
    ("nose", "r_eye", "r_eye"),
    ("r_eye", "r_ear", "r_ear"),
    ("nose", "l_eye", "l_eye"),
    ("l_eye", "l_ear", "l_ear"),
]

JOINT_NAMES = [
    "nose", "neck",
    "r_shoulder", "l_shoulder", "r_elbow", "l_elbow", "r_wrist", "l_wrist",
    "r_hip", "l_hip", "r_knee", "l_knee", "r_ankle", "l_ankle",
    "r_eye", "l_eye", "r_ear", "l_ear",
]

# --------------------------------------------------------------------------
# Canonical proportion tables
# --------------------------------------------------------------------------
# Landmark heights as a fraction of total figure height H, measured from the
# top of the head. Two canonical anchors are defined — a 5-head-tall child and
# a 7.5-head-tall adult — and linearly interpolated by ``head_count``.
# (Values follow standard constructive-anatomy proportions; the adult column
# matches the hardcoded anchors of the legacy generate_openpose_strip.py.)

CHILD_HC = 5.0
ADULT_HC = 7.5

# landmark : (fraction at head_count=5.0, fraction at head_count=7.5)
_PROPORTIONS: Dict[str, Tuple[float, float]] = {
    "eye":      (0.100, 0.060),   # eye line ~mid-head
    "ear":      (0.112, 0.067),
    "nose":     (0.132, 0.083),
    "neck":     (0.244, 0.155),   # OpenPose neck keypoint (base of neck)
    "shoulder": (0.272, 0.171),   # shoulder/acromion line
    "elbow":    (0.460, 0.393),   # elbows at waist level, arms in mild A-pose
    "wrist":    (0.570, 0.520),
    "hip":      (0.540, 0.496),   # greater trochanter / OpenPose hip keypoint
    "knee":     (0.730, 0.780),
    "ankle":    (0.964, 0.986),   # ankle joint just above the ground line
}

# Base half-widths as a multiple of the head unit u = H / head_count.
SHOULDER_HALF_BASE = 0.62         # biacromial half-width
HIP_HALF_BASE = 0.42              # hip joint half-width
ANKLE_HALF_BASE = 0.30            # natural standing ankle spacing (half)
KNEE_INSET = 0.95                 # knees slightly inside the ankle line
EYE_OFF = 0.13                    # front-view eye offset from centerline (u)
EAR_OFF = 0.26                    # front-view ear offset from centerline (u)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

class ConfigError(ValueError):
    """Raised for invalid parameter values or unknown config keys."""


@dataclass
class PoseConfig:
    # --- semantic body parameters -------------------------------------
    height_scale: float = 0.95
    head_count: float = 7.0
    shoulder_width: float = 1.0
    hip_width: float = 1.0
    stance_width: float = 1.0
    elbow_flare: float = 0.05

    # --- layout / rendering --------------------------------------------
    ground_margin: int = 40          # px between ground_y and canvas bottom
    crop_fraction: float = 0.22      # head-crop depth, fraction of figure H
    line_width: int = 11
    joint_radius: int = 7
    draw_ground_line: bool = True
    labels: bool = False
    background: Tuple[int, int, int] = (0, 0, 0)

    # --- output ----------------------------------------------------------
    out: Optional[str] = None
    meta: Optional[str] = None

    # Keys accepted in a JSON config file (semantic + style + output).
    CONFIG_KEYS = {
        "height_scale", "head_count", "shoulder_width", "hip_width",
        "stance_width", "elbow_flare", "preset",
        "ground_margin", "crop_fraction", "line_width", "joint_radius",
        "draw_ground_line", "labels", "background", "out", "meta",
    }

    RANGES = {
        "height_scale": (0.5, 1.05),
        "head_count": (4.0, 9.0),
        "shoulder_width": (0.3, 2.0),
        "hip_width": (0.3, 2.0),
        "stance_width": (0.3, 2.5),
        "elbow_flare": (-0.5, 1.5),
        "crop_fraction": (0.10, 0.45),
    }

    def validate(self) -> None:
        for name, (lo, hi) in self.RANGES.items():
            v = getattr(self, name)
            if not (lo <= v <= hi):
                raise ConfigError(
                    f"{name}={v} out of range [{lo}, {hi}]")
        for name in ("ground_margin", "line_width"):
            v = getattr(self, name)
            if not isinstance(v, int) or v < 0:
                raise ConfigError(f"{name} must be a non-negative integer, got {v!r}")
        if self.ground_margin > HEIGHT // 2:
            raise ConfigError(f"ground_margin={self.ground_margin} too large")
        if self.ground_margin + self.height_scale * REFERENCE_HEIGHT > HEIGHT:
            raise ConfigError(
                f"height_scale={self.height_scale} with ground_margin={self.ground_margin} "
                f"would run the figure off the top of the {HEIGHT}px canvas")
        if self.joint_radius < 0 or self.joint_radius > 40:
            raise ConfigError(f"joint_radius={self.joint_radius} out of range [0, 40]")


PRESETS: Dict[str, Dict[str, Any]] = {
    "petite_woman": {
        "height_scale": 0.90,
        "head_count": 6.8,
        "shoulder_width": 0.90,
        "hip_width": 1.10,
        "stance_width": 0.85,
        "elbow_flare": 0.10,
    },
    "little_boy": {
        "height_scale": 0.70,
        "head_count": 5.0,
        "shoulder_width": 0.92,
        "hip_width": 1.02,
        "stance_width": 1.05,
        "elbow_flare": 0.20,
    },
    "heroic_male": {
        "height_scale": 1.02,
        "head_count": 7.8,
        "shoulder_width": 1.20,
        "hip_width": 0.94,
        "stance_width": 1.15,
        "elbow_flare": 0.00,
    },
}


def _parse_background(value: Any) -> Tuple[int, int, int]:
    """Accept '#rrggbb', 'rrggbb' or [r, g, b]."""
    if isinstance(value, (list, tuple)) and len(value) == 3:
        r, g, b = (int(c) for c in value)
    elif isinstance(value, str):
        s = value.strip().lstrip("#")
        if len(s) != 6:
            raise ConfigError(f"bad background color {value!r}")
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    else:
        raise ConfigError(f"bad background color {value!r}")
    return (r, g, b)


def config_from_dict(data: Dict[str, Any],
                     base: Optional[PoseConfig] = None) -> PoseConfig:
    """Build a PoseConfig from a flat JSON dict, validating unknown keys.

    ``base`` (optional) is the config to apply on top of — used so a CLI
    --preset can be overridden by file keys while preserving precedence.
    """
    unknown = set(data) - PoseConfig.CONFIG_KEYS
    if unknown:
        raise ConfigError(
            f"unknown config key(s): {sorted(unknown)}; "
            f"valid keys: {sorted(PoseConfig.CONFIG_KEYS)}")
    cfg = base if base is not None else PoseConfig()
    if "preset" in data:
        name = data["preset"]
        if name not in PRESETS:
            raise ConfigError(
                f"unknown preset {name!r}; available: {sorted(PRESETS)}")
        for k, v in PRESETS[name].items():
            setattr(cfg, k, v)
    for key in ("height_scale", "head_count", "shoulder_width", "hip_width",
                "stance_width", "elbow_flare", "ground_margin",
                "crop_fraction", "line_width", "joint_radius",
                "draw_ground_line", "labels", "out", "meta"):
        if key in data:
            setattr(cfg, key, data[key])
    if "background" in data:
        cfg.background = _parse_background(data["background"])
    for k in ("ground_margin", "line_width", "joint_radius"):
        v = getattr(cfg, k)
        if isinstance(v, float) and v.is_integer():
            setattr(cfg, k, int(v))
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------
# Body model — shared anchors and per-view skeletons
# --------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def landmark_fractions(head_count: float) -> Dict[str, float]:
    """Interpolate canonical landmark fractions for a given head count."""
    t = _clamp((head_count - CHILD_HC) / (ADULT_HC - CHILD_HC), 0.0, 1.0)
    return {name: c + (a - c) * t for name, (c, a) in _PROPORTIONS.items()}


@dataclass
class Anchors:
    """Shared vertical anchors + widths — identical for all three views."""
    height_px: float
    head_unit_px: float          # u = H / head_count
    ground_y: float
    head_top_y: float
    neck_y: float
    shoulder_y: float
    hip_y: float
    knee_y: float
    ankle_y: float
    shoulder_half: float
    hip_half: float
    ankle_half: float
    # y of every canonical landmark (eye/ear/nose/elbow/wrist included),
    # computed once and shared by all three views.
    landmark_y: Dict[str, float] = field(default_factory=dict)

    def y(self, name: str) -> float:
        return getattr(self, f"{name}_y")


def compute_anchors(cfg: PoseConfig) -> Anchors:
    """Compute the single shared anchor set used by every view."""
    h = cfg.height_scale * REFERENCE_HEIGHT
    ground_y = float(HEIGHT - cfg.ground_margin)
    head_top_y = ground_y - h
    u = h / cfg.head_count
    fr = landmark_fractions(cfg.head_count)

    landmark_y = {name: head_top_y + f * h for name, f in fr.items()}

    return Anchors(
        height_px=h,
        head_unit_px=u,
        ground_y=ground_y,
        head_top_y=head_top_y,
        neck_y=landmark_y["neck"],
        shoulder_y=landmark_y["shoulder"],
        hip_y=landmark_y["hip"],
        knee_y=landmark_y["knee"],
        ankle_y=landmark_y["ankle"],
        shoulder_half=SHOULDER_HALF_BASE * u * cfg.shoulder_width,
        hip_half=HIP_HALF_BASE * u * cfg.hip_width,
        ankle_half=ANKLE_HALF_BASE * u * cfg.stance_width,
        landmark_y=landmark_y,
    )


def _extra_face_offsets(a: Anchors) -> Tuple[float, float]:
    return EYE_OFF * a.head_unit_px, EAR_OFF * a.head_unit_px


def build_front(cx: int, a: Anchors, cfg: PoseConfig) -> Dict[str, Optional[Tuple[float, float]]]:
    """Front view. Character's right side appears on the viewer's left."""
    u = a.head_unit_px
    flare_e = cfg.elbow_flare * 0.20 * u          # outward elbow push
    flare_w = cfg.elbow_flare * 0.12 * u          # wrists follow slightly
    elbow_off = a.shoulder_half + 0.22 * u + flare_e
    wrist_off = elbow_off + 0.18 * u + flare_w
    knee_off = a.ankle_half * KNEE_INSET
    eye_off, ear_off = _extra_face_offsets(a)

    ly = a.landmark_y
    return {
        "nose": (float(cx), ly["nose"]),
        "neck": (float(cx), a.neck_y),
        "r_shoulder": (cx - a.shoulder_half, a.shoulder_y),
        "l_shoulder": (cx + a.shoulder_half, a.shoulder_y),
        "r_elbow": (cx - elbow_off, ly["elbow"]),
        "l_elbow": (cx + elbow_off, ly["elbow"]),
        "r_wrist": (cx - wrist_off, ly["wrist"]),
        "l_wrist": (cx + wrist_off, ly["wrist"]),
        "r_hip": (cx - a.hip_half, a.hip_y),
        "l_hip": (cx + a.hip_half, a.hip_y),
        "r_knee": (cx - knee_off, a.knee_y),
        "l_knee": (cx + knee_off, a.knee_y),
        "r_ankle": (cx - a.ankle_half, a.ankle_y),
        "l_ankle": (cx + a.ankle_half, a.ankle_y),
        "r_eye": (cx - eye_off, ly["eye"]),
        "l_eye": (cx + eye_off, ly["eye"]),
        "r_ear": (cx - ear_off, ly["ear"]),
        "l_ear": (cx + ear_off, ly["ear"]),
    }


def build_back(cx: int, a: Anchors, cfg: PoseConfig) -> Dict[str, Optional[Tuple[float, float]]]:
    """Back view: horizontally mirrored front, no nose/eyes (occluded)."""
    front = build_front(cx, a, cfg)
    back: Dict[str, Optional[Tuple[float, float]]] = {}
    for name, p in front.items():
        if p is None or name in ("nose", "r_eye", "l_eye"):
            # nose and eyes are occluded in the back view; ears stay visible
            back[name] = None
        else:
            # Mirror x about the panel center while keeping anatomical names,
            # so the character's right side appears on the viewer's right.
            x, y = p
            back[name] = (2 * cx - x, y)
    return back


def build_side(cx: int, a: Anchors, cfg: PoseConfig) -> Dict[str, Optional[Tuple[float, float]]]:
    """Strict 90-degree left side profile facing left (matches legacy view).

    Only the near-side (left) limbs are drawn; small x-offsets suggest depth.
    Vertical anchors are identical to the front/back views.
    """
    u = a.head_unit_px
    eye_off, ear_off = _extra_face_offsets(a)
    flare_e = cfg.elbow_flare * 0.10 * u
    flare_w = cfg.elbow_flare * 0.06 * u

    ly = a.landmark_y
    return {
        "nose": (cx - 0.30 * u, ly["nose"]),
        "neck": (cx + 0.035 * u, a.neck_y),
        "l_shoulder": (float(cx), a.shoulder_y),
        "r_shoulder": None,
        "l_elbow": (cx + 0.08 * u + flare_e, ly["elbow"]),
        "r_elbow": None,
        "l_wrist": (cx - 0.02 * u + flare_w, ly["wrist"]),
        "r_wrist": None,
        "l_hip": (cx + 0.02 * u, a.hip_y),
        "r_hip": None,
        "l_knee": (cx - 0.035 * u, a.knee_y),
        "r_knee": None,
        "l_ankle": (cx + 0.035 * u, a.ankle_y),
        "r_ankle": None,
        "l_eye": (cx - 0.17 * u, ly["eye"]),
        "r_eye": None,
        "l_ear": (cx + 0.09 * u, ly["ear"]),
        "r_ear": None,
    }


# All intermediate landmark heights (nose/eye/ear/elbow/wrist) live in
# ``Anchors.landmark_y`` — computed once in compute_anchors() so that every
# view uses exactly the same y values.


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def draw_limb(draw: ImageDraw.ImageDraw, p1, p2, color, width: int) -> None:
    if p1 is None or p2 is None:
        return
    draw.line([p1, p2], fill=color, width=width)


def draw_joint(draw: ImageDraw.ImageDraw, p, radius: int) -> None:
    if p is None or radius <= 0:
        return
    x, y = p
    draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=JOINT_COLOR)


def build_skeletons(cfg: PoseConfig, a: Anchors) -> Dict[str, Dict[str, Optional[Tuple[float, float]]]]:
    return {
        "front": build_front(PANEL_CENTERS["front"], a, cfg),
        "side": build_side(PANEL_CENTERS["side"], a, cfg),
        "back": build_back(PANEL_CENTERS["back"], a, cfg),
    }


def render_strip(cfg: PoseConfig) -> Tuple[Image.Image, Anchors, Dict[str, Dict]]:
    """Render the 3-panel strip. Returns (image, anchors, skeletons)."""
    a = compute_anchors(cfg)
    skeletons = build_skeletons(cfg, a)

    img = Image.new("RGB", (WIDTH, HEIGHT), cfg.background)
    draw = ImageDraw.Draw(img)

    if cfg.draw_ground_line:
        for view in VIEW_ORDER:
            x1, _, x2, _ = PANEL_BOUNDS[view]
            gy = a.ground_y
            draw.line([(x1 + 8, gy), (x2 - 8, gy)], fill=(64, 64, 64), width=2)

    for view in VIEW_ORDER:
        pts = skeletons[view]
        for ja, jb, ckey in LIMBS:
            draw_limb(draw, pts.get(ja), pts.get(jb), COLORS[ckey], cfg.line_width)
        for name in JOINT_NAMES:
            draw_joint(draw, pts.get(name), cfg.joint_radius)

    if cfg.labels:
        for view in VIEW_ORDER:
            x1, _, _, _ = PANEL_BOUNDS[view]
            draw.text((x1 + 10, 8), view.upper(), fill=(150, 150, 150))

    return img, a, skeletons


# --------------------------------------------------------------------------
# Sidecar metadata
# --------------------------------------------------------------------------

def head_crop_bbox(view: str, a: Anchors, cfg: PoseConfig) -> List[float]:
    """Head/Neck/Collarbone crop box [x1, y1, x2, y2] for one panel.

    Covers the top ``crop_fraction`` (~22%) of the character height, but never
    crops above mid-collarbone (midpoint between neck base and shoulder line).
    """
    cx = float(PANEL_CENTERS[view])
    px1, _, px2, _ = PANEL_BOUNDS[view]
    pad = 8.0

    # horizontal extent: collarbone/shoulder span plus margin, clamped to panel
    half = max(a.shoulder_half, 0.55 * a.head_unit_px) + 0.25 * a.head_unit_px
    x1 = max(px1 + pad, cx - half)
    x2 = min(px2 - pad, cx + half)

    # vertical extent: top of head (with small pad) down to ~crop_fraction*H,
    # floored at mid-collarbone so the neck is always included.
    collarbone_mid_y = a.neck_y + 0.5 * (a.shoulder_y - a.neck_y)
    y1 = max(0.0, a.head_top_y - pad)
    y2 = min(float(HEIGHT), max(a.head_top_y + cfg.crop_fraction * a.height_px,
                                collarbone_mid_y))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def build_meta(cfg: PoseConfig, a: Anchors,
               skeletons: Dict[str, Dict]) -> Dict[str, Any]:
    panels = []
    for i, view in enumerate(VIEW_ORDER):
        pts = skeletons[view]
        bbox = head_crop_bbox(view, a, cfg)
        panels.append({
            "view": view,
            "panel_index": i,
            "panel_bounds": PANEL_BOUNDS[view],
            "center_x": PANEL_CENTERS[view],
            "head_neck_collarbone_crop": {
                "bbox": bbox,
                "description": ("Head/Neck/Collarbone crop: top of head down to "
                                "~crop_fraction of character height, floored at "
                                "mid-collarbone."),
                "height_fraction_of_character": round(
                    (bbox[3] - bbox[1]) / a.height_px, 4),
            },
            "joints": {name: ([round(p[0], 1), round(p[1], 1)] if p else None)
                       for name, p in pts.items()},
        })

    cfg_dict = asdict(cfg)
    cfg_dict.pop("out", None)
    cfg_dict.pop("meta", None)

    return {
        "version": 1,
        "generator": "generate_openpose_3view.py",
        "canvas": {"width": WIDTH, "height": HEIGHT},
        "panel_width": PANEL_WIDTH,
        "view_order": VIEW_ORDER,
        "config": cfg_dict,
        # Shared anchors — identical across all three views by construction.
        "anchors": {
            "ground_y": round(a.ground_y, 1),
            "head_top_y": round(a.head_top_y, 1),
            "neck_y": round(a.neck_y, 1),
            "shoulder_y": round(a.shoulder_y, 1),
            "hip_y": round(a.hip_y, 1),
            "knee_y": round(a.knee_y, 1),
            "ankle_y": round(a.ankle_y, 1),
        },
        "character": {
            "height_px": round(a.height_px, 1),
            "head_unit_px": round(a.head_unit_px, 2),
            "shoulder_half_width_px": round(a.shoulder_half, 1),
            "hip_half_width_px": round(a.hip_half, 1),
            "ankle_half_spacing_px": round(a.ankle_half, 1),
        },
        "panels": panels,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _load_config_file(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read config file {path}: {e}") from e
    except json.JSONDecodeError as e:
        raise ConfigError(f"invalid JSON in {path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"config file {path} must contain a JSON object")
    return data


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="generate_openpose_3view.py",
        description=("Render a 1536x1024 3-panel OpenPose wireframe strip "
                     "(Front | Side | Back) with semantic body parameters."),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                   help="built-in body preset")
    p.add_argument("--config", type=Path, default=None, metavar="JSON",
                   help="JSON config file (keys: height_scale, head_count, "
                        "shoulder_width, hip_width, stance_width, elbow_flare, "
                        "preset, and optional style/output keys)")
    p.add_argument("--out", type=Path, default=None,
                   help=f"output PNG path (default: {DEFAULT_OUT})")
    p.add_argument("--meta", type=Path, default=None, metavar="JSON",
                   help=("sidecar metadata path "
                         f"(default: <out dir>/{DEFAULT_META_NAME})"))
    p.add_argument("--no-meta", action="store_true",
                   help="skip writing the sidecar JSON")
    p.add_argument("--height-scale", type=float, default=None,
                   help="figure height, 0.5..1.05 (relative to canvas)")
    p.add_argument("--head-count", type=float, default=None,
                   help="heads tall (5.0 child .. 7.8 heroic male)")
    p.add_argument("--shoulder-width", type=float, default=None,
                   help="shoulder half-width multiplier")
    p.add_argument("--hip-width", type=float, default=None,
                   help="hip half-width multiplier")
    p.add_argument("--stance-width", type=float, default=None,
                   help="ankle spacing multiplier")
    p.add_argument("--elbow-flare", type=float, default=None,
                   help="subtle outward elbow posture adjustment (-0.5..1.5)")
    p.add_argument("--ground-margin", type=int, default=None,
                   help="px between ground baseline and canvas bottom")
    p.add_argument("--crop-fraction", type=float, default=None,
                   help="head-crop depth as fraction of figure height")
    p.add_argument("--line-width", type=int, default=None)
    p.add_argument("--joint-radius", type=int, default=None)
    p.add_argument("--labels", action="store_true", default=None,
                   help="draw FRONT/SIDE/BACK panel labels")
    p.add_argument("--no-ground-line", action="store_true",
                   help="hide the subtle ground baseline")
    p.add_argument("--list-presets", action="store_true",
                   help="print built-in presets and exit")
    p.add_argument("--print-config", action="store_true",
                   help="print the resolved config as JSON and exit")
    return p


def resolve_config(args: argparse.Namespace) -> PoseConfig:
    """Precedence: defaults < preset < config file < CLI flags."""
    cfg = PoseConfig()                                   # defaults
    if args.preset is not None:                          # --preset
        for k, v in PRESETS[args.preset].items():
            setattr(cfg, k, v)
    if args.config is not None:                          # config file on top
        data = _load_config_file(args.config)
        cfg = config_from_dict(data, base=cfg)

    # CLI flags (highest precedence)
    cli_map = {
        "height_scale": args.height_scale,
        "head_count": args.head_count,
        "shoulder_width": args.shoulder_width,
        "hip_width": args.hip_width,
        "stance_width": args.stance_width,
        "elbow_flare": args.elbow_flare,
        "ground_margin": args.ground_margin,
        "crop_fraction": args.crop_fraction,
        "line_width": args.line_width,
        "joint_radius": args.joint_radius,
    }
    for k, v in cli_map.items():
        if v is not None:
            setattr(cfg, k, v)
    if args.labels is not None:
        cfg.labels = args.labels
    if args.no_ground_line:
        cfg.draw_ground_line = False
    if args.out is not None:
        cfg.out = str(args.out)
    if args.meta is not None:
        cfg.meta = str(args.meta)

    cfg.validate()
    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        for name, vals in sorted(PRESETS.items()):
            print(f"{name}: " + ", ".join(f"{k}={v}" for k, v in vals.items()))
        return 0

    try:
        cfg = resolve_config(args)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.print_config:
        print(json.dumps(asdict(cfg), indent=2))
        return 0

    out_path = Path(cfg.out) if cfg.out else DEFAULT_OUT
    img, anchors, skeletons = render_strip(cfg)
    meta = build_meta(cfg, anchors, skeletons)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    print(f"Saved OpenPose 3-view strip ({WIDTH}x{HEIGHT}) to: {out_path}")

    if not args.no_meta:
        meta_path = Path(cfg.meta) if cfg.meta else out_path.parent / DEFAULT_META_NAME
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Saved sidecar metadata to: {meta_path}")

    a = anchors
    print(f"  ground_y={a.ground_y:.1f}  head_top_y={a.head_top_y:.1f}  "
          f"shoulder_y={a.shoulder_y:.1f}  hip_y={a.hip_y:.1f}  "
          f"(shared across all 3 views; figure height {a.height_px:.0f}px, "
          f"{cfg.head_count:g} heads)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
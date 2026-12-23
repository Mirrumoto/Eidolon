"""Prompt assembly for the 3-view turnaround sheet.

The long, strict parts of the prompt live here in code. The LLM (or the user) only supplies a short
character description plus semantic body parameters, so small models cannot break the layout rules.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

DEFAULT_CANVAS = (1536, 1024)
RESOLUTIONS = {"standard": (1152, 768), "large": (1536, 1024)}

PREFIX = (
    "character turnaround sheet containing exactly three full-body figures arranged in a single horizontal row "
    "evenly spaced across the {w}x{h} frame with no outer side margins on a solid flat pure white background, "
    "strictly orthographic flat studio photography, zero perspective distortion: first figure on the far left is "
    "front view facing directly toward the camera, second figure in the center is strict 90-degree left side "
    "profile facing left, third figure on the far right is back view facing directly away from the camera, "
    "one front, one left side, one back."
)

BODY = (
    "Same exact character in all three views, raw unedited studio photograph of {description}, {build}, wearing {outfit}, "
    "visible skin pores, slight natural skin tone variations, subtle natural asymmetry, unretouched candid film grain, "
    "matte fabric, shot on 85mm lens, sharp focus across the entire body, full body head to toe in all three views, "
    "identical height, head level and feet aligned across the bottom edge, standing upright in a neutral A-pose, "
    "arms relaxed slightly away from sides with clear white space between arms and torso, palms facing slightly inward, "
    "feet shoulder-width apart, barefoot, {hair} tied up in a tight high bun or ponytail, completely exposing the neck, "
    "ears, and shoulders, "
)

SUFFIX = (
    "flat even shadowless overcast studio lighting, soft diffuse illumination with clean natural albedo colors, "
    "no rim light and no dramatic key light, no harsh nose or cheek shadows, "
    "pure solid white seamless background, strictly three figures total, nothing else in frame"
)

SDXL_TEMPLATE = (
    "character turnaround sheet, three full-body views of the same character in one horizontal row: "
    "front view, left side profile, back view, evenly spaced, orthographic, plain white background, "
    "{description}, {build}, wearing {outfit}, {hair} tied up in a high bun, barefoot, neutral A-pose, "
    "arms slightly away from body, head to toe, same height, photo, natural skin texture, film grain, "
    "flat even shadowless overcast studio lighting, clean diffuse albedo colors, sharp focus, nothing else in frame"
)

BASELINE_NEGATIVE = (
    "four figures, five figures, six figures, extra figures, missing view, repeated view, duplicate front view, "
    "duplicate side view, duplicate back view, two side views, mirrored views, turnaround sheet grid, multiple rows, "
    "clustered in center, wide side margins, narrow layout, cramped figures, touching figures, overlapping figures, "
    "three-quarter view, 3/4 view, angled view, looking over shoulder, twisted torso, two panels, multiple people, crowd, "
    "grey bodysuit, charcoal bodysuit, full-body suit, jumpsuit, catsuit, zentai, leotard, loose hair strands, "
    "flyaway hair, tendrils, wispy hair, hair on shoulders, hair covering face, flowing hair, 3d render, cgi, "
    "octane render, unreal engine, anime, cartoon, illustration, painting, doll, mannequin, waxy skin, smooth skin, "
    "silicone, cgi skin, beauty filter, studio retouching, poreless, plastic skin, glossy skin, airbrushed, heavy makeup, "
    "dramatic lighting, harsh shadows, rim lighting, backlighting, dramatic key light, single key light, "
    "harsh nose shadow, harsh cheek shadow, strong directional lighting, colored lights, perspective, depth of field, bokeh, "
    "blurry, cropped, cut off feet, cut off head, dynamic pose, hands on hips, crossed arms, arms touching torso, "
    "baggy clothing, skirts, capes, accessories, jewelry, props, text, labels, grid lines, borders, watermark, "
    "grey gradient background, studio floor shadow, mismatched outfits, different people"
)

_BANNED = re.compile(
    r"\b(lifelike|3d render|cgi|octane render|unreal engine|hyper-?realistic|glossy|grey|gray|charcoal|bodysuit)\b",
    re.I,
)
_NEGATION = re.compile(r"\b(?:no|not|without|never|none)\b[^,;.]*", re.I)

EXAMPLE_SPEC = {
    "description": "a woman in her late twenties with warm olive skin, soft brown eyes and a calm neutral expression",
    "build": "slender athletic build, narrow hips, broad shoulders",
    "outfit": "a fitted forest green athletic crop top and fitted black athletic shorts",
    "hair_color": "dark brown",
    "extra_negative": "",
}


@dataclass
class PoseParams:
    """Semantic body parameters for the OpenPose wireframe generator.

    Field names, defaults and ranges mirror ``generate_openpose_3view.py`` (PoseConfig), so a
    PoseParams built here can be handed to that script unchanged. Values outside a range are
    clamped instead of rejected: an extreme LLM answer should degrade gracefully, not crash.
    """

    height_scale: float = 0.95
    head_count: float = 7.0
    shoulder_width: float = 1.0
    hip_width: float = 1.0
    stance_width: float = 1.0
    elbow_flare: float = 0.05

    RANGES = {
        "height_scale": (0.5, 1.05),
        "head_count": (4.0, 9.0),
        "shoulder_width": (0.3, 2.0),
        "hip_width": (0.3, 2.0),
        "stance_width": (0.3, 2.5),
        "elbow_flare": (-0.5, 1.5),
    }

    @classmethod
    def from_dict(cls, data: dict) -> "PoseParams":
        """Coerce a flat dict (possibly from an LLM) into clamped floats. Missing keys keep defaults.

        Raises ValueError/TypeError for values that are not numbers at all, so callers can turn
        that into a loud, retryable failure instead of silently guessing.
        """
        out = cls()
        if not isinstance(data, dict):
            return out
        for name, (lo, hi) in cls.RANGES.items():
            value = data.get(name)
            if value is None or value == "":
                continue
            number = float(value)
            setattr(out, name, max(lo, min(hi, number)))
        return out

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CharacterSpec:
    description: str = ""
    build: str = ""
    outfit: str = ""
    hair_color: str = ""
    extra_negative: str = ""
    pose_params: PoseParams = field(default_factory=PoseParams)

    TEXT_FIELDS = ("description", "build", "outfit", "hair_color", "extra_negative")

    @classmethod
    def from_dict(cls, data: dict) -> "CharacterSpec":
        return cls(
            **{k: str(data.get(k, "") or "") for k in cls.TEXT_FIELDS},
            pose_params=PoseParams.from_dict(data.get("pose_params") or {}),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def clean_positive(text: str) -> str:
    """Remove quotes, negations and words that hurt realism or the white-background cut-out."""
    text = text.replace('"', "").replace("'", "")
    text = _NEGATION.sub("", text)
    text = _BANNED.sub("", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"(,\s*){2,}", ", ", text)
    return text.strip(" ,;.")


def clean_negative(text: str) -> str:
    return re.sub(r"\s{2,}", " ", text.replace('"', "").replace("'", "")).strip(" ,;.")


def build_prompts(spec: CharacterSpec, style: str = "t5", canvas: tuple[int, int] = DEFAULT_CANVAS) -> tuple[str, str]:
    """Return (positive, negative) for the given prompt style (t5 | qwen | sdxl) and sheet size."""
    d = clean_positive(spec.description) or "an adult person"
    b = clean_positive(spec.build) or "average build"
    o = clean_positive(spec.outfit) or "a fitted dark green top and fitted black shorts"
    c = clean_positive(spec.hair_color)
    hair = f"{c} hair" if c else "hair"

    if style == "sdxl":
        positive = SDXL_TEMPLATE.format(description=d, build=b, outfit=o, hair=hair)
    else:
        positive = f"{PREFIX.format(w=canvas[0], h=canvas[1])} {BODY.format(description=d, build=b, outfit=o, hair=hair)}{SUFFIX}"

    extra = clean_negative(spec.extra_negative)
    negative = f"{BASELINE_NEGATIVE}, {extra}" if extra else BASELINE_NEGATIVE
    return positive, negative


def example_prompts(style: str, canvas: tuple[int, int] = DEFAULT_CANVAS) -> tuple[str, str]:
    return build_prompts(CharacterSpec.from_dict(EXAMPLE_SPEC), style, canvas)


# -- subject / rule split ------------------------------------------------------------------------
# The Concept tab shows the character *subject* on its own and offers the turnaround boilerplate as
# toggleable rules. Every clause below is copied verbatim from PREFIX / BODY / SUFFIX (or
# SDXL_TEMPLATE); nothing is invented. ``build_prompts`` above stays the single source of truth for
# the full templates — the headless runner and saved configs keep using it unchanged.


@dataclass(frozen=True)
class PromptRule:
    """One toggleable group of turnaround boilerplate clauses."""

    key: str
    label: str
    hint: str  # what switching the rule off actually drops from the prompt
    clauses: tuple[str, ...]  # verbatim template clauses, emitted in order when the rule is on


def _split_clauses(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


# The framing rule carries the sheet's canvas size, so its clause is a format string, not plain text.
FRAMING_CLAUSE = PREFIX
# Structural glue that is never a rule: it opens BODY and closes SUFFIX in every bundled workflow.
BODY_HEAD = "Same exact character in all three views, raw unedited studio photograph of"
FIGURES_TAIL = "strictly three figures total, nothing else in frame"

PROMPT_RULES: tuple[PromptRule, ...] = (
    PromptRule("framing", "3-view orthographic framing",
               "The three-views-in-a-row layout and the sheet's canvas size.",
               (FRAMING_CLAUSE,)),
    PromptRule("skin", "Natural skin & matte fabric",
               "Skin pores, natural tone variations, film grain and matte fabric — the anti-CG look.",
               _split_clauses("visible skin pores, slight natural skin tone variations, subtle natural asymmetry, "
                              "unretouched candid film grain, matte fabric")),
    PromptRule("focus", "Sharp focus, head to toe",
               "The 85mm full-body sharp-focus framing of every figure.",
               _split_clauses("shot on 85mm lens, sharp focus across the entire body, full body head to toe in all three views")),
    PromptRule("pose", "Neutral A-pose alignment",
               "Identical height, feet aligned, upright A-pose with arms relaxed away from the body.",
               _split_clauses("identical height, head level and feet aligned across the bottom edge, standing upright in a neutral A-pose, "
                              "arms relaxed slightly away from sides with clear white space between arms and torso, palms facing slightly inward, "
                              "feet shoulder-width apart, barefoot")),
    PromptRule("hair", "Hair tied up, neck exposed",
               "The hair-tied-up clause that keeps the neck, ears and shoulders visible for the 3D pass.",
               ("{hair} tied up in a tight high bun or ponytail, completely exposing the neck, ears, and shoulders",)),
    PromptRule("lighting", "Flat studio lighting",
               "Shadowless overcast studio lighting with clean albedo colours and no dramatic lights.",
               _split_clauses("flat even shadowless overcast studio lighting, soft diffuse illumination with clean natural albedo colors, "
                              "no rim light and no dramatic key light, no harsh nose or cheek shadows")),
    PromptRule("background", "Clean white background",
               "The pure solid white seamless background the cut-out step relies on.",
               ("pure solid white seamless background",)),
)

RULE_KEYS = tuple(rule.key for rule in PROMPT_RULES)


def default_rule_state() -> dict[str, bool]:
    """Every rule on: the composed prompt then equals ``build_prompts`` output byte for byte."""
    return {key: True for key in RULE_KEYS}


def subject_from_spec(spec: CharacterSpec) -> str:
    """The character block that fills the templates' subject slots (description, build, outfit)."""
    d, b, o = clean_positive(spec.description), clean_positive(spec.build), clean_positive(spec.outfit)
    return f"{d}, {b}, wearing {o}" if d or b or o else ""


def example_subject() -> str:
    """The example character block the Subject edit starts with (the templates' character slots)."""
    return subject_from_spec(CharacterSpec.from_dict(EXAMPLE_SPEC))


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def compose_positive(subject: str, rules: dict[str, bool], style: str = "t5",
                     canvas: tuple[int, int] = DEFAULT_CANVAS, hair: str = "") -> str:
    """The prompt for a run: the Subject text plus whichever rule clauses are enabled.

    Slot-faithful by construction: the subject fills the templates' character slots and each rule
    contributes its verbatim boilerplate clauses, so with ``example_subject()`` every rule on and
    ``hair`` set to the example's hair colour the result equals ``build_prompts`` output exactly.
    Clauses already present in the subject (a pasted full prompt, or an assistant write-back) are
    never emitted a second time. Disabling a rule simply drops its clauses; nothing is rewritten.
    """
    clean = clean_positive(subject.strip()) or "an adult person"
    hair_word = f"{clean_positive(hair)} hair" if clean_positive(hair) else "hair"
    seen = _norm(subject)  # the dedupe guard: never repeat boilerplate the subject already carries

    def emit(clause: str):
        clause = clause.strip()
        return None if not clause or _norm(clause) in seen else clause

    if style == "sdxl":
        # SDXL_TEMPLATE's own clauses, in template order; the framing rule also covers its tail.
        head = ("character turnaround sheet, three full-body views of the same character in one horizontal row: "
                "front view, left side profile, back view, evenly spaced, orthographic, plain white background")
        parts = [head] if rules.get("framing", True) else []
        parts.append(clean)
        for enabled, clause in (
            (rules.get("hair", True), f"{hair_word} tied up in a high bun"),
            (rules.get("pose", True), "barefoot, neutral A-pose, arms slightly away from body, head to toe, same height"),
            (rules.get("skin", True), "photo, natural skin texture, film grain"),
            (rules.get("lighting", True), "flat even shadowless overcast studio lighting, clean diffuse albedo colors"),
            (rules.get("focus", True), "sharp focus"),
            (rules.get("framing", True), "nothing else in frame"),
        ):
            if enabled:
                emitted = emit(clause)
                if emitted:
                    parts.append(emitted)
        return ", ".join(parts)

    # t5: PREFIX, then BODY's segments around the subject, then SUFFIX — the exact build_prompts order.
    body: list[str] = []
    head = emit(BODY_HEAD)
    body.append(f"{head} {clean}" if head else clean)
    for rule in PROMPT_RULES:
        if rule.key == "framing" or not rules.get(rule.key, True):
            continue
        for raw in rule.clauses:
            clause = raw.format(hair=hair_word) if "{hair}" in raw else raw
            emitted = emit(clause)
            if emitted:
                body.append(emitted)
    tail = emit(FIGURES_TAIL)
    if tail:
        body.append(tail)
    framing = ""
    if rules.get("framing", True):
        clause = emit(FRAMING_CLAUSE.format(w=canvas[0], h=canvas[1]))
        framing = f"{clause} " if clause else ""
    return framing + ", ".join(body)


# Subject phrases that clash with boilerplate the rules inject. Deliberately narrow: only pairs a
# turnaround sheet genuinely cannot honour, so the inline note stays rare and trustworthy.
CONFLICTS: tuple[tuple[str, str, str], ...] = (
    ("nude", "skin", "The skin rule adds matte-fabric and skin-texture wording that assumes clothing; "
                     "turn the rule off or reword the subject."),
)


def find_conflicts(subject: str, rules: dict[str, bool]) -> list[tuple[str, str]]:
    """(rule key, message) pairs where the Subject text contradicts an enabled rule.

    Non-destructive by design: this only ever feeds a hint label — user text is never rewritten.
    """
    low = _norm(subject)
    found: list[tuple[str, str]] = []
    for phrase, key, message in CONFLICTS:
        if rules.get(key, True) and phrase in low and all(k != key for k, _ in found):
            found.append((key, message))
    return found

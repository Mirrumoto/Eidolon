"""Prompt assembly for the 3-view turnaround sheet.

The long, strict parts of the prompt live here in code. The LLM (or the user) only supplies a short
character description, so small models cannot break the layout rules.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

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
    "soft even diffused studio lighting, flat shadowless illumination, pure solid white seamless background, "
    "strictly three figures total, nothing else in frame"
)

SDXL_TEMPLATE = (
    "character turnaround sheet, three full-body views of the same character in one horizontal row: "
    "front view, left side profile, back view, evenly spaced, orthographic, plain white background, "
    "{description}, {build}, wearing {outfit}, {hair} tied up in a high bun, barefoot, neutral A-pose, "
    "arms slightly away from body, head to toe, same height, photo, natural skin texture, film grain, "
    "soft even studio lighting, sharp focus, nothing else in frame"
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
    "dramatic lighting, harsh shadows, rim lighting, backlighting, colored lights, perspective, depth of field, bokeh, "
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
class CharacterSpec:
    description: str = ""
    build: str = ""
    outfit: str = ""
    hair_color: str = ""
    extra_negative: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "CharacterSpec":
        return cls(**{k: str(data.get(k, "") or "") for k in asdict(cls()).keys()})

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

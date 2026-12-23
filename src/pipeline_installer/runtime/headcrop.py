"""Head/neck/collarbone crops from a generated turnaround sheet.

After ComfyUI has produced the 3-view sheet (and BiRefNet has removed the background for the
view split), ``wireframe_meta.json`` — written next to the OpenPose strip by
``generate_openpose_3view.py`` — carries an exact head/neck/collarbone bounding box per panel.
The wireframe only says where the figure was *asked* to stand; image models follow the pose
strip loosely (Z-Image-Turbo drifts by several percent), so a fixed box can start below the
crown. The crop is therefore anchored to the figure actually drawn: the top of its silhouette
(non-background pixels of the white cut-out sheet) plus a small headroom margin, and it reaches
down the same fraction of the *measured* figure height that the wireframe box covered. The
wireframe box stays as the fallback when the sheet is not a clean cut-out.
Each box is padded onto a clean square canvas, following the same Hunyuan3D input convention as
AutoSplitThreeViewsByMask: solid white background, content centered, resized so its longest edge
fills ~88% of the canvas.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Union

HEAD_CROP_SIZE = 1024
CANVAS_FILL_FRACTION = 0.88  # the crop's longest edge fills this fraction of the canvas (~901px at 1024)
WHITE = (255, 255, 255)
HEAD_VIEWS = ("front", "side", "back")
SILHOUETTE_TOLERANCE = 14      # per-channel distance from the background colour that still counts as figure
MIN_BACKGROUND_SHARE = 0.35    # less background than this: not a cut-out sheet, keep the wireframe box
MIN_ROW_FRACTION = 0.006       # a row needs this share of the panel width as figure before it sets the top/bottom
HEADROOM_FRACTION = 0.012      # empty space kept above the crown, as a fraction of the measured figure height
HEAD_BAND_FRACTION = 0.06      # top slice of the figure (fraction of its height) that centres the crop horizontally
_COMFY_STEM_RE = re.compile(r"^(?P<prefix>.+?)_(?P<counter>\d+_?)$")


class HeadCropError(RuntimeError):
    pass


def head_filename(sheet_path: Union[str, Path], view: str) -> str:
    """Match ComfyUI's ``<prefix>_<view>_<counter>.png`` naming convention.

    Example: ``ComfyUI_00001_.png`` + ``"front"`` -> ``"ComfyUI_head_front_00001_.png"``.
    Falls back to ``<stem>_head_<view>.png`` if the sheet name has no numeric counter suffix.
    """
    if view not in HEAD_VIEWS:
        raise HeadCropError(f"unknown panel view {view!r} in wireframe metadata")
    stem = Path(sheet_path).stem
    match = _COMFY_STEM_RE.match(stem)
    if match:
        return f"{match.group('prefix')}_head_{view}_{match.group('counter')}.png"
    return f"{stem}_head_{view}.png"


def load_meta(path: Union[str, Path]) -> dict:
    """Read and minimally validate a wireframe_meta.json sidecar."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise HeadCropError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise HeadCropError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("panels"), list) or not data["panels"]:
        raise HeadCropError(f"{path} has no panels; is it a wireframe_meta.json from generate_openpose_3view.py?")
    return data


def _panel_box(panel: dict, sheet_w: int, sheet_h: int, meta_w: int, meta_h: int) -> tuple[int, int, int, int]:
    """One panel's head crop box, scaled from the meta canvas to the actual sheet size and clamped."""
    view = panel.get("view")
    if view not in HEAD_VIEWS:
        raise HeadCropError(f"unknown panel view {view!r} in wireframe metadata")
    try:
        x1, y1, x2, y2 = panel["head_neck_collarbone_crop"]["bbox"]
        sx, sy = sheet_w / meta_w, sheet_h / meta_h
        box = (int(float(x1) * sx), int(float(y1) * sy), int(float(x2) * sx), int(float(y2) * sy))
    except (KeyError, TypeError, ValueError) as exc:
        raise HeadCropError(f"panel {view!r} has no usable head crop bbox: {exc}") from exc
    x1 = max(0, min(box[0], sheet_w - 2))
    y1 = max(0, min(box[1], sheet_h - 2))
    x2 = max(x1 + 2, min(box[2], sheet_w))
    y2 = max(y1 + 2, min(box[3], sheet_h))
    return x1, y1, x2, y2


def _foreground_mask(panel: "Image.Image") -> tuple["Image.Image", float]:
    """L-mode mask (255 = figure) of everything in ``panel`` that differs from its background colour,
    and the share of the panel that is background.

    The background is the colour of the panel corners (pure white on the composited cut-out sheet).
    The share is taken before a 3x3 erosion drops stray one- and two-pixel specks left by the
    background removal, so noise cannot masquerade as a clean background.
    """
    from PIL import Image, ImageChops, ImageFilter

    w, h = panel.size
    corners = [panel.getpixel(p) for p in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]
    background = max(set(corners), key=corners.count)
    diff = ImageChops.difference(panel, Image.new("RGB", panel.size, background))
    red, green, blue = diff.split()
    strongest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    raw = strongest.point(lambda v: 255 if v > SILHOUETTE_TOLERANCE else 0)
    return raw.filter(ImageFilter.MinFilter(3)), raw.histogram()[0] / float(w * h)


def measure_silhouette(panel: "Image.Image") -> Optional[tuple[int, int, float]]:
    """Top row, bottom row and head centre x of the figure in one panel, or None when unusable.

    ``None`` means the panel does not look like a cut-out sheet (too little background, or no
    figure rows), so the caller keeps the wireframe box. Rows count as figure only when at least
    ``MIN_ROW_FRACTION`` of the panel width is foreground, which ignores leftover specks above the
    head. The head centre is the middle of the figure's top ``HEAD_BAND_FRACTION`` slice.
    """
    from PIL import Image

    w, h = panel.size
    mask, background_share = _foreground_mask(panel)
    if background_share < MIN_BACKGROUND_SHARE:
        return None
    fill = mask.resize((1, h), Image.Resampling.BOX).tobytes()  # per-row share of figure, 0..255
    needed = max(3.0, MIN_ROW_FRACTION * w)
    rows = [r for r, v in enumerate(fill) if v / 255.0 * w >= needed]
    if not rows:
        return None
    top, bottom = rows[0], rows[-1]
    band = mask.crop((0, top, w, min(h, top + max(4, round(HEAD_BAND_FRACTION * (bottom - top))))))
    extent = band.getbbox()
    centre = (extent[0] + extent[2]) / 2.0 if extent else w / 2.0
    return top, bottom, centre


def _silhouette_box(
    sheet: "Image.Image", panel: dict, meta: dict,
    sheet_w: int, sheet_h: int, meta_w: int, meta_h: int,
) -> Optional[tuple[int, int, int, int]]:
    """The wireframe box re-anchored to the figure's real crown; None keeps the wireframe box."""
    try:
        meta_height = float(meta["character"]["height_px"])
        meta_top = float(meta["anchors"]["head_top_y"])
        mx1, my1, mx2, my2 = (float(v) for v in panel["head_neck_collarbone_crop"]["bbox"])
    except (KeyError, TypeError, ValueError):
        return None
    if meta_height <= 0:
        return None
    sx = sheet_w / meta_w
    try:
        bounds = panel["panel_bounds"]
        px1, px2 = int(float(bounds[0]) * sx), int(float(bounds[2]) * sx)
    except (KeyError, TypeError, ValueError, IndexError):
        index = HEAD_VIEWS.index(panel["view"])
        px1, px2 = index * sheet_w // 3, (index + 1) * sheet_w // 3
    px1, px2 = max(0, px1), min(sheet_w, px2)
    if px2 - px1 < 8:
        return None
    measured = measure_silhouette(sheet.crop((px1, 0, px2, sheet_h)))
    if measured is None:
        return None
    top, bottom, centre = measured
    figure = float(bottom - top)
    if figure < 0.25 * sheet_h:  # a sliver, not a standing figure
        return None
    half = (mx2 - mx1) / 2.0 / meta_height * figure  # the wireframe box proportions, on the drawn figure
    depth = (my2 - meta_top) / meta_height * figure
    cx = px1 + centre
    x1, x2 = max(px1, round(cx - half)), min(px2, round(cx + half))
    y1, y2 = max(0, round(top - HEADROOM_FRACTION * figure)), min(sheet_h, round(top + depth))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def head_crop_boxes(
    sheet: "Image.Image", meta: dict, dynamic: bool = True
) -> list[tuple[str, tuple[int, int, int, int], str]]:
    """``(view, box, source)`` per panel; ``source`` is ``"silhouette"`` or ``"wireframe"``."""
    canvas = meta.get("canvas") or {}
    meta_w, meta_h = int(canvas.get("width", 1536)), int(canvas.get("height", 1024))
    sheet_w, sheet_h = sheet.size
    boxes = []
    for panel in meta["panels"]:
        base = _panel_box(panel, sheet_w, sheet_h, meta_w, meta_h)
        found = _silhouette_box(sheet, panel, meta, sheet_w, sheet_h, meta_w, meta_h) if dynamic else None
        boxes.append((panel["view"], found or base, "silhouette" if found else "wireframe"))
    return boxes


def _fit_crop_to_canvas(crop: "Image.Image", size: int, background: tuple[int, int, int]) -> "Image.Image":
    """Resize ``crop`` (aspect preserved) so its longest edge fills ~88% of a ``size`` x ``size``
    canvas, then center it on a solid ``background`` square.

    Hunyuan3D input convention (AutoSplitThreeViewsByMask): the head should fill the frame, not
    sit at native resolution in the middle of a mostly empty canvas.
    """
    from PIL import Image  # lazy: same reason as in crop_heads

    max_dim = int(size * CANVAS_FILL_FRACTION)
    scale = max_dim / float(max(crop.size))
    crop = crop.resize(
        (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (size, size), background)
    canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return canvas


def crop_heads(
    sheet_path: Union[str, Path],
    meta_path: Union[str, Path],
    out_dir: Union[str, Path],
    size: int = HEAD_CROP_SIZE,
    background: tuple[int, int, int] = WHITE,
    dynamic: bool = True,
) -> list[Path]:
    """Crop Front/Side/Back head boxes from ``sheet_path`` and save them as 1024x1024 PNGs.

    With ``dynamic`` (default) each box is anchored to the top of the figure actually drawn on the
    sheet (see ``head_crop_boxes``); ``dynamic=False`` uses the wireframe boxes unchanged.
    Output filenames inherit the sheet's prefix and counter (e.g.
    ``ComfyUI_head_front_00001_.png``) so subsequent runs do not overwrite earlier crops.
    Returns the written paths in front/side/back order. Raises HeadCropError (loudly) when the
    sheet, the metadata or a bbox is unusable — never silently skips a view.
    """
    from PIL import Image  # lazy: the installer app itself does not need Pillow until this runs

    sheet_path, meta_path, out_dir = Path(sheet_path), Path(meta_path), Path(out_dir)
    if not sheet_path.is_file():
        raise HeadCropError(f"turnaround sheet not found: {sheet_path}")
    meta = load_meta(meta_path)

    with Image.open(sheet_path) as img:
        sheet = img.convert("RGB")
        canvases: list[tuple[str, "Image.Image"]] = []
        for view, box, _source in head_crop_boxes(sheet, meta, dynamic):
            crop = sheet.crop(box)
            # Same convention as AutoSplitThreeViewsByMask: content fills ~88% of the canvas, centered on white.
            canvases.append((view, _fit_crop_to_canvas(crop, size, background)))

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for view, canvas_img in canvases:
        dest = out_dir / head_filename(sheet_path, view)
        canvas_img.save(dest, "PNG")
        written.append(dest)
    return written


def find_sheet_image(outputs: dict, output_dir: Path, node_id: str = "28") -> Optional[Path]:
    """Locate the saved full turnaround sheet in a ComfyUI history entry.

    Prefers the image saved by node ``node_id`` (the full-sheet SaveImage, consistent across all
    bundled workflows) and falls back to the first output image of any node.
    """

    def candidate(node: dict) -> Optional[Path]:
        for img in node.get("images", []):
            if isinstance(img, dict) and img.get("filename") and img.get("type", "output") == "output":
                return output_dir / img.get("subfolder", "") / img["filename"]
        return None

    entry = outputs.get(node_id)
    if isinstance(entry, dict):
        found = candidate(entry)
        if found is not None:
            return found
    for node in outputs.values():
        if isinstance(node, dict):
            found = candidate(node)
            if found is not None:
                return found
    return None
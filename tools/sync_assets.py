"""Copy the current live pipeline files into assets/ and regenerate the Z-Image and SDXL workflows.

Run after you change the workflow, wireframe script, wireframe image or custom node in the main project:
    python tools/sync_assets.py [--root C:\\AI\\3DPipeline]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
sys.path.insert(0, str(HERE))

import make_workflows  # noqa: E402

# (node id, input) pairs that define the sheet size and the pose image
CANVAS_FIELDS = [("24", "width"), ("24", "height"), ("27:17", "width"), ("27:17", "height"), ("27:13", "resolution"), ("41", "image")]


def class_types(wf: dict) -> set[str]:
    return {n["class_type"] for n in wf.values()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HERE.parent.parent, help="main pipeline folder")
    ap.add_argument("--canvas-only", action="store_true", help="carry over only the sheet size and wireframe, not other workflow changes")
    ap.add_argument("--allow-new-nodes", action="store_true", help="accept node types the installer does not know about")
    args = ap.parse_args()
    root = args.root

    src = {
        "workflow": root / "orchestrator" / "workflows" / "text_to_3d_api.json",
        "script": root / "generate_openpose_strip.py",
        "node": root / "ComfyUI" / "custom_nodes" / "auto_split_3view" / "__init__.py",
        "wireframes": sorted((root / "ComfyUI" / "input").glob("3view_wireframe_*.png")),
    }
    missing = [k for k, v in src.items() if not v]
    missing += [k for k, v in src.items() if isinstance(v, Path) and not v.is_file()]
    if missing:
        print("Missing source files:", ", ".join(missing))
        return 1

    live_wf = json.loads(src["workflow"].read_text(encoding="utf-8"))
    current = json.loads((ASSETS / "workflows" / "chroma.json").read_text(encoding="utf-8"))
    if args.canvas_only:
        for nid, key in CANVAS_FIELDS:
            current[nid]["inputs"][key] = live_wf[nid]["inputs"][key]
        (ASSETS / "workflows" / "chroma.json").write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    else:
        new = class_types(live_wf) - class_types(current)
        if new and not args.allow_new_nodes:
            print(f"The live workflow uses node types the installer does not provide: {', '.join(sorted(new))}.")
            print("Use --canvas-only to carry over just the size, or --allow-new-nodes after adding those nodes to the installer.")
            return 1
        shutil.copy2(src["workflow"], ASSETS / "workflows" / "chroma.json")
    shutil.copy2(src["node"], ASSETS / "custom_nodes" / "auto_split_3view" / "__init__.py")

    script = src["script"].read_text(encoding="utf-8")
    script = re.sub(
        r'DEFAULT_OUT = Path\(r"[^"]*?(3view_wireframe_\d+x\d+\.png)"\)',
        r'DEFAULT_OUT = Path(__file__).resolve().parent.parent / "ComfyUI" / "input" / "\1"',
        script,
    )
    (ASSETS / "scripts" / "generate_openpose_strip.py").write_text(script, encoding="utf-8")

    for old in (ASSETS / "input").glob("3view_wireframe_*.png"):
        old.unlink()
    wf = json.loads((ASSETS / "workflows" / "chroma.json").read_text(encoding="utf-8"))
    used = wf["41"]["inputs"]["image"]
    for png in src["wireframes"]:
        if png.name == used:
            shutil.copy2(png, ASSETS / "input" / png.name)
    if not (ASSETS / "input" / used).is_file():
        print(f"The workflow uses {used} but it was not found in {root / 'ComfyUI' / 'input'}.")
        return 1

    make_workflows.main()
    print("Synced. Now run: python tools/validate_workflows.py --comfy-dir <ComfyUI>  and  python -m pytest")
    return 0


if __name__ == "__main__":
    sys.exit(main())

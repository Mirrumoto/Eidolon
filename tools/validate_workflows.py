"""Validate all bundled workflows. Usage:
    python tools/validate_workflows.py [--comfy-dir C:\\path\\to\\ComfyUI] [--comfy-python C:\\path\\to\\ComfyUI\\.venv\\Scripts\\python.exe]

Without --comfy-python only the static checks run. With it, ComfyUI is imported on the CPU for exact input checks.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pipeline_installer.manifest import Manifest  # noqa: E402
from pipeline_installer.validate import scan_known_node_classes, validate_head_workflow, validate_workflow  # noqa: E402

MODELS = {"chroma": "chroma.json", "zimage": "zimage.json", "sdxl": "sdxl.json"}
HEAD_WORKFLOW = "hunyuan3d_head.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-dir", type=Path)
    ap.add_argument("--comfy-python", type=Path)
    args = ap.parse_args()

    manifest = Manifest.load()
    custom = ROOT / "assets" / "custom_nodes"
    known = scan_known_node_classes(args.comfy_dir, [custom]) if args.comfy_dir else None

    failed = False
    for model_id, fname in MODELS.items():
        wf = json.loads((ROOT / "assets" / "workflows" / fname).read_text(encoding="utf-8"))
        errors = validate_workflow(wf, manifest, model_id, known)
        print(f"{fname}: {'OK' if not errors else 'FAILED'}")
        for e in errors:
            print("   ", e)
        failed |= bool(errors)

    head_wf = json.loads((ROOT / "assets" / "workflows" / HEAD_WORKFLOW).read_text(encoding="utf-8"))
    errors = validate_head_workflow(head_wf, manifest, known)
    print(f"{HEAD_WORKFLOW}: {'OK' if not errors else 'FAILED'}")
    for e in errors:
        print("   ", e)
    failed |= bool(errors)

    if args.comfy_dir and args.comfy_python:
        files = [str(ROOT / "assets" / "workflows" / f) for f in [*MODELS.values(), HEAD_WORKFLOW]]
        out = subprocess.run(
            [str(args.comfy_python), str(ROOT / "tools" / "comfy_inner_check.py"), str(args.comfy_dir), str(custom), *files],
            capture_output=True, text=True,
        )
        if out.returncode != 0:
            print("import check crashed:\n", out.stderr[-2000:])
            return 2
        result = json.loads(out.stdout.strip().splitlines()[-1])
        print(f"ComfyUI import check: {'OK' if not result['errors'] else 'FAILED'}")
        for e in result["errors"]:
            print("   ", e)
        failed |= bool(result["errors"])

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

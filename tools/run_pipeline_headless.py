"""Run one Eidolon workflow headlessly against the installed runtime.

    python tools/run_pipeline_headless.py [--workflow assets\\workflows\\chroma.json]
                                          [--description "..."] [--outfit "..."]
                                          [--hair-color "..."] [--seed N]
                                          [--height-scale F] [--head-count F] [--shoulder-width F]
                                          [--hip-width F] [--stance-width F] [--elbow-flare F]
                                          [--controlnet-strength F] [--controlnet-end-percent F]
                                          [--head-pass] [--head-octree-resolution N]
                                          [--merge-head | --no-merge-head] [--force-python-merge]
                                          [--body-cut-height F] [--head-cut-height F] [--blend-radius F]
                                          [--head-scale-multiplier F]
                                          [--install-dir C:\\Eidolon] [--comfy-url URL]

Reads the install configuration from EIDOLON_HOME (default C:\\Eidolon), patches and queues the
workflow in ComfyUI through the repo's orchestrator, and prints a JSON summary of the output
files. ComfyUI must already be running (start it with the "Start ComfyUI" shortcut or the app).

When any --pose-* flag is given, the OpenPose wireframe strip is regenerated from those body
parameters into the install's ComfyUI input folder before the run, and 1024x1024 white-padded head
crops (dynamically named after the saved sheet, e.g. ComfyUI_head_front_00001_.png) are written
next to the turnaround output.

With --head-pass a second pass follows: the three head crops are fed into the standalone
high-octree head workflow (assets/workflows/hunyuan3d_head.json) and the resulting head GLB is
reported as head_glb_files. The head pass needs the head crops, so it defaults to the standard
body proportions when no --pose-* flag is given.

With --merge-head (the default whenever --head-pass is on) the high-octree head is then grafted
onto the full-body mesh: Blender is used when installed, otherwise the pure-Python
trimesh/manifold3d backend; --force-python-merge always picks the Python backend so both can be
tested side by side. --body-cut-height / --head-cut-height give explicit neck cut planes (fractions
of each mesh's height); by default each mesh's own neck pinch is auto-detected. --blend-radius
tunes the seam band (fraction of body height). Merged files are reported as merged_glb_files with
merge_backend.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pipeline_installer.config import InstallConfig  # noqa: E402
from pipeline_installer.runtime.orchestrator import run_pipeline  # noqa: E402
from pipeline_installer.runtime.prompts import DEFAULT_CANVAS, CharacterSpec, PoseParams, build_prompts  # noqa: E402

WORKFLOWS = ROOT / "assets" / "workflows"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workflow", type=Path, help="workflow JSON to run (default: the installed image model's workflow)")
    ap.add_argument("--description", default="")
    ap.add_argument("--build", default="")
    ap.add_argument("--outfit", default="")
    ap.add_argument("--hair-color", default="")
    ap.add_argument("--extra-negative", default="")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--height-scale", type=float, help="OpenPose wireframe: figure height 0.5..1.05")
    ap.add_argument("--head-count", type=float, help="OpenPose wireframe: heads tall 4..9")
    ap.add_argument("--shoulder-width", type=float, help="OpenPose wireframe: shoulder multiplier 0.3..2.0")
    ap.add_argument("--hip-width", type=float, help="OpenPose wireframe: hip multiplier 0.3..2.0")
    ap.add_argument("--stance-width", type=float, help="OpenPose wireframe: ankle spacing multiplier 0.3..2.5")
    ap.add_argument("--elbow-flare", type=float, help="OpenPose wireframe: elbow posture -0.5..1.5")
    ap.add_argument("--controlnet-strength", type=float, help="override the ControlNet strength (workflow default 0.70)")
    ap.add_argument("--controlnet-end-percent", type=float, help="override the ControlNet end percent (workflow default 0.80)")
    ap.add_argument("--head-pass", action="store_true",
                    help="after the full-body pass, rebuild the head at high octree resolution from the head crops")
    ap.add_argument("--head-octree-resolution", type=int,
                    help="octree resolution for the head pass (default: 512 from hunyuan3d_head.json)")
    ap.add_argument("--merge-head", action=argparse.BooleanOptionalAction, default=None,
                    help="graft the high-octree head onto the full-body mesh after the head pass "
                         "(default: on with --head-pass; use --no-merge-head to disable)")
    ap.add_argument("--force-python-merge", action="store_true",
                    help="use the pure-Python trimesh/manifold3d merge backend even when Blender is installed")
    ap.add_argument("--body-cut-height", type=float,
                    help="body neck cut plane as a fraction of body height from the feet "
                         "(default: auto-detect the neck pinch in the top 20%%)")
    ap.add_argument("--head-cut-height", type=float,
                    help="head mid-neck cut plane as a fraction of head height from its bottom "
                         "(default: auto-detect the neck pinch below the chin)")
    ap.add_argument("--cut-height", type=float, help="deprecated alias for --body-cut-height")
    ap.add_argument("--head-scale-multiplier", type=float, default=1.0,
                    help="multiply the auto-computed head scale factor to dial proportions (default 1.0)")
    ap.add_argument("--blend-radius", type=float,
                    help="seam blend band half-width as a fraction of body height (default 0.03)")
    ap.add_argument("--install-dir", type=Path, help="Eidolon install root (default: EIDOLON_HOME or C:\\Eidolon)")
    ap.add_argument("--comfy-url", help="override the ComfyUI URL from the install configuration")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--head-timeout", type=int,
                    help="seconds allowed for the head pass (default: --timeout, but at least 3600)")
    args = ap.parse_args()

    install_dir = args.install_dir or Path(os.environ.get("EIDOLON_HOME", r"C:\Eidolon"))
    cfg = InstallConfig.load(install_dir)

    if args.workflow:
        wf_path = args.workflow.resolve()
    else:
        wf_path = WORKFLOWS / f"{cfg.image_model}.json"
    if not wf_path.is_file():
        print(f"Workflow not found: {wf_path}", file=sys.stderr)
        return 2
    workflow = json.loads(wf_path.read_text(encoding="utf-8"))

    spec = CharacterSpec(args.description, args.build, args.outfit, args.hair_color, args.extra_negative)
    positive, negative = build_prompts(spec, cfg.prompt_style, DEFAULT_CANVAS)

    pose_values = {
        "height_scale": args.height_scale,
        "head_count": args.head_count,
        "shoulder_width": args.shoulder_width,
        "hip_width": args.hip_width,
        "stance_width": args.stance_width,
        "elbow_flare": args.elbow_flare,
    }
    if any(v is not None for v in pose_values.values()):
        pose_params: PoseParams | None = PoseParams.from_dict({k: v for k, v in pose_values.items() if v is not None})
    elif args.head_pass:
        pose_params = PoseParams()  # the head pass needs the wireframe metadata to crop the head
    else:
        pose_params = None

    base_url = args.comfy_url or cfg.comfy_url
    output_dir = cfg.comfy_dir / "output"
    merge_head = args.merge_head if args.merge_head is not None else args.head_pass
    print(f"Workflow : {wf_path}")
    print(f"Install  : {install_dir} (image model: {cfg.image_model})")
    print(f"ComfyUI  : {base_url}")
    if pose_params is not None:
        print(f"Pose     : {json.dumps(pose_params.to_dict())}")
    if args.head_pass:
        print(f"Head pass: on (octree resolution {args.head_octree_resolution or 'from hunyuan3d_head.json'})")
    if merge_head:
        backend = "python (forced)" if args.force_python_merge else "auto (Blender when installed)"
        body_cut = args.body_cut_height if args.body_cut_height is not None else args.cut_height
        print(f"Merge    : on ({backend}; body cut {body_cut if body_cut is not None else 'auto'}, "
              f"head cut {args.head_cut_height if args.head_cut_height is not None else 'auto'}, "
              f"blend radius {args.blend_radius if args.blend_radius is not None else 0.03})")

    result = run_pipeline(
        base_url, workflow, positive, negative, output_dir, seed=args.seed, timeout_secs=args.timeout,
        pose_params=pose_params, input_dir=cfg.comfy_dir / "input",
        controlnet_strength=args.controlnet_strength, controlnet_end_percent=args.controlnet_end_percent,
        run_head_pass=args.head_pass, head_octree_resolution=args.head_octree_resolution,
        merge_head=merge_head, force_python_merge=args.force_python_merge,
        body_cut_height=args.body_cut_height if args.body_cut_height is not None else args.cut_height,
        head_cut_height=args.head_cut_height, blend_radius=args.blend_radius,
        blender_path=Path(cfg.blender_path) if cfg.blender_path else None,
        head_scale_multiplier=args.head_scale_multiplier,
        head_timeout_secs=args.head_timeout,
    )

    summary = {
        "prompt_id": result.prompt_id,
        "seeds": result.seeds,
        "glb_files": [str(p) for p in result.glb_files],
        "image_files": [str(p) for p in result.image_files],
        "head_files": [str(p) for p in result.head_files],
        "head_prompt_id": result.head_prompt_id,
        "head_seeds": result.head_seeds,
        "head_glb_files": [str(p) for p in result.head_glb_files],
        "merged_glb_files": [str(p) for p in result.merged_glb_files],
        "merge_backend": result.merge_backend,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
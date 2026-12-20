"""Generate the Z-Image-Turbo and SDXL workflows from the proven Chroma workflow.

The 3D half (background removal, view split, Hunyuan3D) is copied unchanged; only the 2D image stage differs.
Node IDs are kept identical across all three workflows so the orchestrator can patch them the same way:
22 positive prompt, 23 negative prompt, 25 2D sampler, 19_7 3D sampler.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "workflows"


def node(class_type: str, title: str, **inputs):
    return {"inputs": inputs, "class_type": class_type, "_meta": {"title": title}}


def make_zimage(base: dict) -> dict:
    wf = copy.deepcopy(base)
    for nid in ("36", "40", "42", "43"):
        wf.pop(nid, None)

    wf["21"] = node("UNETLoader", "Load Diffusion Model (Z-Image-Turbo)", unet_name="z_image_turbo_bf16.safetensors", weight_dtype="default")
    wf["34"] = node("CLIPLoader", "Load CLIP (Qwen3 4B)", clip_name="qwen_3_4b_fp8_mixed.safetensors", type="lumina2")
    wf["40"] = node("ModelPatchLoader", "Load Z-Image Fun ControlNet", name="Z-Image-Turbo-Fun-Controlnet-Union.safetensors")
    wf["42"] = node(
        "ZImageFunControlnet", "Apply Z-Image Fun ControlNet (3-View Lock)",
        strength=0.8, start_percent=0.0, end_percent=0.7,
        model=["21", 0], model_patch=["40", 0], vae=["35", 0], image=["41", 0],
    )
    wf["25"]["inputs"].update(
        steps=12, cfg=1, sampler_name="res_multistep", scheduler="simple",
        model=["42", 0], positive=["22", 0], negative=["23", 0],
    )
    wf["25"]["_meta"]["title"] = "KSampler (2D, Z-Image-Turbo)"
    return wf


def make_sdxl(base: dict) -> dict:
    wf = copy.deepcopy(base)
    for nid in ("34", "35", "36", "43"):
        wf.pop(nid, None)

    wf["21"] = node("CheckpointLoaderSimple", "Load Checkpoint (SDXL)", ckpt_name="sd_xl_base_1.0.safetensors")
    wf["22"]["inputs"]["clip"] = ["21", 1]
    wf["23"]["inputs"]["clip"] = ["21", 1]
    wf["40"] = node("ControlNetLoader", "Load ControlNet (SDXL OpenPose)", control_net_name="controlnet-openpose-sdxl-1.0.safetensors")
    wf["42"]["inputs"].update(
        strength=0.85, start_percent=0.0, end_percent=0.8,
        positive=["22", 0], negative=["23", 0], control_net=["40", 0], image=["41", 0], vae=["21", 2],
    )
    wf["24"]["inputs"].update(width=1152, height=768)
    wf["27:17"]["inputs"].update(width=1152, height=768)  # white background must match the sampler canvas
    wf["27:13"]["inputs"]["resolution"] = 1024
    wf["25"]["inputs"].update(
        steps=30, cfg=6, sampler_name="dpmpp_2m", scheduler="karras",
        model=["21", 0], positive=["42", 0], negative=["42", 1],
    )
    wf["25"]["_meta"]["title"] = "KSampler (2D, SDXL)"
    wf["26"]["inputs"]["vae"] = ["21", 2]
    return wf


def main() -> None:
    base = json.loads((ASSETS / "chroma.json").read_text(encoding="utf-8"))
    for name, wf in (("zimage.json", make_zimage(base)), ("sdxl.json", make_sdxl(base))):
        (ASSETS / name).write_text(json.dumps(wf, indent=2) + "\n", encoding="utf-8")
        print("wrote", name)


if __name__ == "__main__":
    main()

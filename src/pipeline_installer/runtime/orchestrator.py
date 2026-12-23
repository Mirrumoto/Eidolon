"""Talks to ComfyUI: patches the workflow, queues it, waits, and reports failures honestly."""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ..paths import assets_path
from .headcrop import HeadCropError, crop_heads, find_sheet_image
from .merge_head_body import MergeError, merge_body_and_head
from .outputs import new_files_since
from .progress import ProgressTracker, Snapshot, fmt_duration, parse_message
from .prompts import DEFAULT_CANVAS, PoseParams
from .websocket import WebSocket, WebSocketError

CLIENT_ID = str(uuid.uuid4())
SAMPLER_ORDER = ("25", "19_7")  # 2D image sampler, then 3D sampler
CLIP_TYPES = ("CLIPTextEncode", "CLIPTextEncodeSDXL")
WIREFRAME_SCRIPT = Path("scripts") / "generate_openpose_3view.py"  # relative to the assets root
CONTROLNET_STRENGTH_DEFAULT = 0.70
CONTROLNET_END_PERCENT_DEFAULT = 0.80
HEAD_WORKFLOW_NAME = "hunyuan3d_head.json"  # standalone high-octree head pass (Phase 3)
HEAD_PASS_MIN_TIMEOUT_SECS = 3600  # the head pass meshes a 512+ octree on the CPU and runs next to a resident assistant
RELEASE_TIMEOUT_SECS = 60  # how long to wait for ComfyUI to apply /free between passes
RELEASE_SETTLE_SAMPLES = 3  # consecutive 1 s VRAM readings that must agree before the release counts as done
RELEASE_SETTLE_GB = 0.25
FILE_MTIME_SLACK_SECS = 2.0  # clock-granularity slack when telling a run's own files from older leftovers
HEARTBEAT_TIMEOUT_SECS = 10  # a CPU-bound node (meshing) can starve ComfyUI's web thread for several seconds
HEARTBEAT_MAX_FAILURES = 5
GIB = 1024**3


class PipelineError(RuntimeError):
    pass


class Cancelled(PipelineError):
    pass


@dataclass
class RunResult:
    prompt_id: str
    seeds: dict[str, int]
    glb_files: list[Path] = field(default_factory=list)
    image_files: list[Path] = field(default_factory=list)
    head_files: list[Path] = field(default_factory=list)  # 1024x1024 head crops, when pose_params were used
    head_prompt_id: str = ""  # pass-2 job id, when the high-octree head pass ran
    head_seeds: dict[str, int] = field(default_factory=dict)  # seeds of the head pass' samplers
    head_glb_files: list[Path] = field(default_factory=list)  # high-octree head meshes, when the head pass ran
    merged_glb_files: list[Path] = field(default_factory=list)  # heads grafted onto the bodies, when merging ran
    merge_backend: str = ""  # "blender" / "python" of the backend(s) that ran, empty when no merge ran


def _http_json(url: str, payload: Optional[dict] = None, timeout: int = 60) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def comfy_alive(base_url: str, timeout: int = 3) -> bool:
    try:
        _http_json(f"{base_url}/system_stats", timeout=timeout)
        return True
    except Exception:
        return False


def free_memory(base_url: str) -> None:
    try:
        _http_json(f"{base_url}/free", {"unload_models": True, "free_memory": True}, timeout=30)
    except Exception as exc:
        # Best effort; the job result matters more. But say so when it fails, otherwise a stuck
        # allocation is invisible until someone checks nvidia-smi / task manager.
        print(f"Warning: ComfyUI /free failed ({exc}); VRAM may stay allocated until ComfyUI exits.", file=sys.stderr)


def vram_stats(base_url: str) -> Optional[tuple[Optional[float], Optional[float]]]:
    """(VRAM in use GB, total VRAM GB or None), read from ComfyUI's /system_stats.

    None when the server is unreachable or reports no device; either number is None when /system_stats
    does not carry it. This is the same plain HTTP read the heartbeat uses — no nvidia-smi, no CUDA:
    it works on whatever backend ComfyUI runs on (ROCm included).
    """
    try:
        device = _http_json(f"{base_url}/system_stats", timeout=HEARTBEAT_TIMEOUT_SECS)["devices"][0]
    except Exception:
        return None

    def gb(key: str) -> Optional[float]:
        try:
            return float(device[key]) / GIB
        except (KeyError, TypeError, ValueError):
            return None

    total, free = gb("vram_total"), gb("vram_free")
    used = total - free if total is not None and free is not None else None
    return used, total


def _vram_in_use_gb(base_url: str) -> Optional[float]:
    """VRAM in use on ComfyUI's device (everything on the card, assistant included), None when unreadable."""
    used, _total = vram_stats(base_url) or (None, None)
    return used


def release_memory(base_url: str, timeout_secs: int = RELEASE_TIMEOUT_SECS) -> Optional[float]:
    """POST /free and wait until ComfyUI has actually unloaded, not just accepted the request.

    ``/free`` only sets a flag that ComfyUI's worker applies the next time it is idle, so firing it and
    queueing the next pass straight away leaves the previous pass' models resident while the next one
    loads. This waits until the VRAM reading stops moving. Returns the GB released, or None when the
    device's memory cannot be read (then nothing is waited for).
    """
    before = _vram_in_use_gb(base_url)
    free_memory(base_url)
    if before is None:
        return None
    readings = [before]
    deadline = time.monotonic() + timeout_secs
    while time.monotonic() < deadline:
        time.sleep(1.0)
        used = _vram_in_use_gb(base_url)
        if used is None:
            break
        readings.append(used)
        recent = readings[-RELEASE_SETTLE_SAMPLES:]
        if len(readings) > RELEASE_SETTLE_SAMPLES and max(recent) - min(recent) < RELEASE_SETTLE_GB:
            break
    else:
        print(f"Warning: ComfyUI was still releasing VRAM after {timeout_secs}s ({readings[-1]:.1f} GB in use).", file=sys.stderr)
    freed = before - readings[-1]
    print(f"ComfyUI memory release: {before:.1f} -> {readings[-1]:.1f} GB of VRAM in use ({freed:.1f} GB freed).", file=sys.stderr)
    return freed


def _trace_to_clip(wf: dict, node_id: Optional[str], branch: str, seen: Optional[set] = None) -> Optional[str]:
    if not node_id or node_id not in wf:
        return None
    seen = seen if seen is not None else set()
    if node_id in seen:
        return None
    seen.add(node_id)
    node = wf[node_id]
    if node.get("class_type") in CLIP_TYPES:
        return node_id
    inputs = node.get("inputs", {})
    for key in (branch, "conditioning", "model"):
        link = inputs.get(key)
        if isinstance(link, list) and link:
            found = _trace_to_clip(wf, link[0], branch, seen)
            if found:
                return found
    return None


def find_prompt_nodes(wf: dict) -> tuple[Optional[str], Optional[str]]:
    sampler = wf.get("25")
    if sampler:
        pos = sampler["inputs"].get("positive")
        neg = sampler["inputs"].get("negative")
        return (
            _trace_to_clip(wf, pos[0] if pos else None, "positive"),
            _trace_to_clip(wf, neg[0] if neg else None, "negative"),
        )
    return None, None


def workflow_canvas(wf: dict) -> tuple[int, int]:
    """Size of the character sheet the workflow generates (node 24)."""
    inputs = wf.get("24", {}).get("inputs", {})
    return int(inputs.get("width", DEFAULT_CANVAS[0])), int(inputs.get("height", DEFAULT_CANVAS[1]))


def apply_resolution(wf: dict, size: tuple[int, int]) -> dict:
    """Set the sheet size and matching wireframe, white background and cut-out resolution."""
    wf = json.loads(json.dumps(wf))
    w, h = size
    wf["24"]["inputs"].update(width=w, height=h)
    wf["27:17"]["inputs"].update(width=w, height=h)
    wf["27:13"]["inputs"]["resolution"] = 1024 if w <= 1152 else 1536
    wf["41"]["inputs"]["image"] = f"3view_wireframe_{w}x{h}.png"
    return wf


def apply_controlnet(wf: dict, strength: Optional[float] = None, end_percent: Optional[float] = None) -> dict:
    """Override the OpenPose ControlNet strength / end percent on node 42 (all bundled workflows).

    Only the values that are not None are changed; the workflow files carry the defaults
    (strength 0.70, end_percent 0.80). Returns a copy, like apply_resolution.
    """
    wf = json.loads(json.dumps(wf))
    node = wf.get("42", {})
    inputs = node.get("inputs", {})
    if strength is not None and "strength" in inputs:
        inputs["strength"] = float(strength)
    if end_percent is not None and "end_percent" in inputs:
        inputs["end_percent"] = float(end_percent)
    return wf


def generate_wireframe(pose_params: PoseParams, input_dir: Path, python_exe: Optional[Path] = None) -> tuple[Path, Path]:
    """Run the bundled OpenPose generator for these body parameters.

    Writes ``3view_wireframe_1536x1024.png`` and ``wireframe_meta.json`` into ``input_dir``
    (the ComfyUI input folder) and returns both paths. Fails loudly with the script's own output
    when anything is wrong.
    """
    script = assets_path(WIREFRAME_SCRIPT.parts[0], WIREFRAME_SCRIPT.parts[1])
    if not script.is_file():
        raise PipelineError(f"The wireframe generator is missing: {script}")
    strip = input_dir / f"3view_wireframe_{DEFAULT_CANVAS[0]}x{DEFAULT_CANVAS[1]}.png"
    meta = input_dir / "wireframe_meta.json"
    cmd = [
        str(python_exe or sys.executable), str(script),
        "--height-scale", f"{pose_params.height_scale:g}",
        "--head-count", f"{pose_params.head_count:g}",
        "--shoulder-width", f"{pose_params.shoulder_width:g}",
        "--hip-width", f"{pose_params.hip_width:g}",
        "--stance-width", f"{pose_params.stance_width:g}",
        "--elbow-flare", f"{pose_params.elbow_flare:g}",
        "--out", str(strip),
        "--meta", str(meta),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PipelineError(f"Could not run the wireframe generator ({script.name}): {exc}") from exc
    if proc.returncode != 0 or not strip.is_file() or not meta.is_file():
        detail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise PipelineError(f"The wireframe generator failed (exit code {proc.returncode}). {detail}")
    return strip, meta


def _assign_seeds(wf: dict, seed: Optional[int]) -> dict[str, int]:
    """Give each sampler its own seed (2D = seed, 3D = seed + 1) and report what was used."""
    samplers = [n for n in SAMPLER_ORDER if n in wf] + [
        n for n, v in wf.items() if v.get("class_type") in ("KSampler", "KSamplerAdvanced") and n not in SAMPLER_ORDER
    ]
    seeds: dict[str, int] = {}
    for offset, nid in enumerate(samplers):
        value = seed + offset if seed is not None else random.randint(1, 2**53 - 1)
        inputs = wf[nid]["inputs"]
        for key in ("seed", "noise_seed"):
            if key in inputs:
                inputs[key] = value
        seeds[nid] = value
    return seeds


def patch_workflow(wf: dict, positive: str, negative: str, seed: Optional[int] = None) -> tuple[dict, dict[str, int]]:
    """Inject prompts and give each sampler its own seed (2D = seed, 3D = seed + 1)."""
    wf = json.loads(json.dumps(wf))
    seeds = _assign_seeds(wf, seed)

    pos_id, neg_id = find_prompt_nodes(wf)
    if not pos_id or not neg_id:
        raise PipelineError("The workflow has no positive/negative prompt nodes.")
    wf[pos_id]["inputs"]["text"] = positive
    wf[neg_id]["inputs"]["text"] = negative
    return wf, seeds


def patch_head_workflow(
    wf: dict, head_files: list[Path], seed: Optional[int] = None, octree_resolution: Optional[int] = None
) -> tuple[dict, dict[str, int]]:
    """Prepare the standalone head workflow for pass 2.

    Points each multi-view LoadImage node (front/side/back) at the given head crop filename by
    following Hunyuan3Dv2ConditioningMultiView -> CLIPVisionEncode -> LoadImage links, seeds every
    sampler, and overrides the octree resolution when one is given. Returns a copy plus the seeds.
    """
    wf = json.loads(json.dumps(wf))
    cond_ids = [nid for nid, n in wf.items() if n.get("class_type") == "Hunyuan3Dv2ConditioningMultiView"]
    if len(cond_ids) != 1:
        raise PipelineError(f"The head workflow needs exactly one Hunyuan3Dv2ConditioningMultiView node, found {len(cond_ids)}.")
    cond = wf[cond_ids[0]]
    for slot, crop in zip(("front", "left", "back"), head_files):
        link = cond["inputs"].get(slot)
        encode_id = link[0] if isinstance(link, list) and link else None
        encode = wf.get(str(encode_id), {}) if encode_id else {}
        img_link = encode.get("inputs", {}).get("image")
        load_id = img_link[0] if isinstance(img_link, list) and img_link else None
        if not load_id or wf.get(str(load_id), {}).get("class_type") != "LoadImage":
            raise PipelineError(f"The head workflow's {slot!r} view is not loaded by a LoadImage node.")
        wf[str(load_id)]["inputs"]["image"] = Path(crop).name  # ComfyUI resolves it inside the input folder

    seeds = _assign_seeds(wf, seed)
    if octree_resolution is not None:
        for node in wf.values():
            if node.get("class_type") == "VAEDecodeHunyuan3D":
                node["inputs"]["octree_resolution"] = int(octree_resolution)
    return wf, seeds


def _history_error(entry: dict) -> Optional[str]:
    status = entry.get("status", {})
    if status.get("status_str") != "error":
        return None
    for kind, data in status.get("messages", []):
        if kind == "execution_error":
            node = data.get("node_type", "a node")
            return f"{node} failed: {data.get('exception_message', 'unknown error').strip()}"
    return "ComfyUI reported an error while running the workflow."


def _collect_files(outputs: dict, output_dir: Path) -> tuple[list[Path], list[Path]]:
    glbs: list[Path] = []
    images: list[Path] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict) and "filename" in value:
            if value.get("type", "output") != "output":
                return
            path = output_dir / value.get("subfolder", "") / value["filename"]
            (glbs if path.suffix.lower() == ".glb" else images).append(path)
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(outputs)
    return glbs, images


def _open_progress_socket(base_url: str) -> Optional[WebSocket]:
    try:
        return WebSocket(base_url.replace("http://", "ws://", 1) + f"/ws?clientId={CLIENT_ID}")
    except Exception:
        return None  # progress is optional; fall back to time-based status


def _queue_and_wait(
    base_url: str,
    patched: dict,
    output_dir: Path,
    cancel: Optional[threading.Event],
    on_progress: Optional[Callable[[Snapshot], None]],
    timeout_secs: int,
    on_files: Optional[Callable[[list[Path]], None]] = None,
) -> tuple[str, dict]:
    """Queue one already-patched workflow and wait for it; returns (prompt_id, outputs).

    ``on_files``, when given, is called with each batch of output files this run writes to
    ``output_dir`` while it runs (matched by mtime against the run's own start time, so previous
    runs' leftovers are never reported). It is also called once more with anything written between
    the last poll and completion, before returning.
    """
    report = on_progress or (lambda _s: None)
    ws = _open_progress_socket(base_url)  # connect first so no early message is missed
    try:
        wall_start = time.time() - FILE_MTIME_SLACK_SECS
        reported: set[Path] = set()

        def report_new_files() -> None:
            if on_files is None:
                return
            fresh = [p for p in new_files_since(output_dir, wall_start) if p not in reported]
            if fresh:
                reported.update(fresh)
                on_files(fresh)

        try:
            resp = _http_json(f"{base_url}/prompt", {"prompt": patched, "client_id": CLIENT_ID})
        except urllib.error.HTTPError as exc:
            raise PipelineError(f"ComfyUI rejected the workflow: {exc.read().decode('utf-8', 'replace')[:1500]}") from exc
        if resp.get("node_errors"):
            raise PipelineError(f"ComfyUI reported node errors: {json.dumps(resp['node_errors'])[:1500]}")
        prompt_id = resp["prompt_id"]

        tracker = ProgressTracker(patched, prompt_id)
        started = time.monotonic()
        last_history = started - 2.0  # poll the history right away
        last_alive = started
        alive_failures = 0
        while True:
            if cancel is not None and cancel.is_set():
                try:
                    _http_json(f"{base_url}/interrupt", {})
                except Exception:
                    pass
                raise Cancelled("Cancelled.")

            if ws is not None:
                try:
                    text = ws.recv_text(1.0)
                    msg = parse_message(text) if text else None
                    if msg:
                        tracker.handle(msg)
                except WebSocketError:
                    ws = None  # keep going with polling only
            else:
                time.sleep(1.0)
            now = time.monotonic()

            if now - last_history >= 2.0:
                last_history = now
                report_new_files()  # show the sheet / cut-outs as soon as this run saves them
                history = _http_json(f"{base_url}/history/{prompt_id}", timeout=30)
                if prompt_id in history:
                    entry = history[prompt_id]
                    error = _history_error(entry)
                    if error:
                        raise PipelineError(error)
                    if entry.get("status", {}).get("completed", True):
                        tracker.handle({"type": "execution_success", "data": {"prompt_id": prompt_id}})
                        report(tracker.snapshot())
                        report_new_files()  # anything saved between the last poll and completion
                        return prompt_id, entry.get("outputs", {})

            if now - last_alive >= 6.0:  # heartbeat: tell a slow job apart from a crashed server
                last_alive = now
                alive_failures = 0 if comfy_alive(base_url, HEARTBEAT_TIMEOUT_SECS) else alive_failures + 1
                if alive_failures >= HEARTBEAT_MAX_FAILURES:
                    raise PipelineError("ComfyUI stopped responding. Check logs\\comfyui.log in the install folder.")

            if now - started > timeout_secs:
                raise PipelineError(f"Timed out after {timeout_secs // 60} minutes.")
            snap = tracker.snapshot()
            if ws is None and not tracker.frac:  # no live progress: show elapsed time only
                snap = Snapshot(None, 0, 0, "Generating...", f"{fmt_duration(snap.elapsed_s)} elapsed", snap.elapsed_s, snap.idle_s)
            report(snap)
    finally:
        if ws is not None:
            ws.close()
        free_memory(base_url)


def _run_head_pass(
    base_url: str,
    result: RunResult,
    output_dir: Path,
    input_dir: Path,
    cancel: Optional[threading.Event],
    on_progress: Optional[Callable[[Snapshot], None]],
    timeout_secs: int,
    seed: Optional[int] = None,
    octree_resolution: Optional[int] = None,
    workflow_path: Optional[Path] = None,
    on_files: Optional[Callable[[list[Path]], None]] = None,
) -> None:
    """Pass 2: rebuild the head at high octree resolution from the pass-1 head crops.

    The three exact crop files are staged into ComfyUI's input folder (LoadImage resolves names
    there) and fed to the standalone head workflow; its SaveGLB node uses a distinct filename
    prefix, so the head mesh never overwrites the full-body GLB. Results are recorded on ``result``.
    """
    if not result.head_files:
        raise PipelineError(
            "The head pass needs the 1024x1024 head crops from the full-body pass; "
            "run it with pose parameters so the turnaround sheet can be cropped."
        )
    wf_path = Path(workflow_path) if workflow_path is not None else assets_path("workflows", HEAD_WORKFLOW_NAME)
    if not wf_path.is_file():
        raise PipelineError(f"The head workflow is missing: {wf_path}")
    head_workflow = json.loads(wf_path.read_text(encoding="utf-8"))

    input_dir.mkdir(parents=True, exist_ok=True)
    staged = [Path(shutil.copy2(crop, input_dir / crop.name)) for crop in result.head_files]

    # The body pass' /free is only a request; make sure its models are really gone before the head loads.
    release_memory(base_url)

    patched, head_seeds = patch_head_workflow(head_workflow, staged, seed=seed, octree_resolution=octree_resolution)
    prompt_id, outputs = _queue_and_wait(base_url, patched, output_dir, cancel, on_progress, timeout_secs,
                                         on_files=on_files)
    glbs, _images = _collect_files(outputs, output_dir)
    if not glbs:
        raise PipelineError("The head pass finished but did not produce a 3D model file.")
    result.head_prompt_id = prompt_id
    result.head_seeds = head_seeds
    result.head_glb_files = glbs


def _run_merge(
    result: RunResult,
    force_python_merge: bool = False,
    body_cut_height: Optional[float] = None,
    head_cut_height: Optional[float] = None,
    blend_radius: Optional[float] = None,
    blender_path: Optional[Path] = None,
    head_scale_multiplier: float = 1.0,
) -> None:
    """Phase 4: graft each high-octree head onto its full-body mesh.

    The merged GLB is written next to its body mesh with a dynamically named, backend-tagged file
    (e.g. ``ComfyUI_merged_python_00002_.glb``) so side-by-side runs never overwrite each other;
    the body and head meshes themselves are left untouched. Records which backend actually ran.
    """
    merged: list[Path] = []
    backends: set[str] = set()
    for body, head in zip(result.glb_files, result.head_glb_files):
        try:
            report = merge_body_and_head(
                body, head, backend="python" if force_python_merge else "auto",
                body_cut_height=body_cut_height, head_cut_height=head_cut_height,
                blend_radius=blend_radius, blender_path=blender_path,
                head_scale_multiplier=head_scale_multiplier,
            )
        except MergeError as exc:
            raise PipelineError(f"The head/body merge failed: {exc}") from exc
        merged.append(report.output)
        backends.add(report.backend)
    result.merged_glb_files = merged
    result.merge_backend = ",".join(sorted(backends))


def run_pipeline(
    base_url: str,
    workflow: dict,
    positive: str,
    negative: str,
    output_dir: Path,
    seed: Optional[int] = None,
    cancel: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[Snapshot], None]] = None,
    timeout_secs: int = 1800,
    resolution: Optional[tuple[int, int]] = None,
    pose_params: Optional[PoseParams] = None,
    input_dir: Optional[Path] = None,
    python_exe: Optional[Path] = None,
    controlnet_strength: Optional[float] = None,
    controlnet_end_percent: Optional[float] = None,
    run_head_pass: bool = False,
    head_octree_resolution: Optional[int] = None,
    head_workflow_path: Optional[Path] = None,
    merge_head: bool = False,
    force_python_merge: bool = False,
    body_cut_height: Optional[float] = None,
    head_cut_height: Optional[float] = None,
    blend_radius: Optional[float] = None,
    blender_path: Optional[Path] = None,
    head_scale_multiplier: float = 1.0,
    wireframe_files: Optional[tuple[Path, Path]] = None,
    head_timeout_secs: Optional[int] = None,
    on_files: Optional[Callable[[list[Path]], None]] = None,
) -> RunResult:
    """Queue one generation and wait for it.

    When ``pose_params`` is given, the OpenPose wireframe strip is regenerated from those body
    parameters into the ComfyUI input folder (default: ``<output_dir>/../input``), the ControlNet
    LoadImage node is pointed at it, and after a successful run the head/neck/collarbone crops
    are written next to the turnaround output as head_front.png / head_side.png / head_back.png.
    ``wireframe_files`` (strip PNG, wireframe_meta.json), already written into the ComfyUI input
    folder, replaces that generation step -- used when the strip comes from the skeleton editor.

    When ``run_head_pass`` is set, a second pass follows: the three 1024x1024 head crops are fed
    into the standalone high-octree head workflow (``head_workflow_path``, default the bundled
    ``hunyuan3d_head.json``) and the resulting head GLB is reported in ``RunResult.head_glb_files``.
    ``head_octree_resolution`` overrides that workflow's octree resolution for the head pass.
    ``head_timeout_secs`` bounds the head pass on its own (default: ``timeout_secs``, but never less
    than ``HEAD_PASS_MIN_TIMEOUT_SECS``). Between the two passes ComfyUI is asked to unload its models
    and the call waits until the VRAM is really released (``release_memory``).

    When ``merge_head`` is set (and the head pass produced meshes), each high-octree head is grafted
    onto its full-body mesh right after pass 2 -- Blender backend when installed, pure Python
    (trimesh + manifold3d) otherwise; ``force_python_merge`` always picks the pure-Python backend.
    ``body_cut_height`` / ``head_cut_height`` give explicit neck cut planes (fractions of each
    mesh's height); None auto-detects each mesh's own neck pinch. ``blend_radius`` tunes the seam
    band (fraction of body height); ``blender_path`` overrides Blender auto-detection;
    ``head_scale_multiplier`` multiplies the auto-computed head scale. Merged files
    are reported in ``RunResult.merged_glb_files`` together with the backend that ran in
    ``RunResult.merge_backend``.

    When the run finishes -- successfully or with an error -- ComfyUI is asked to unload its
    models and free VRAM (POST /free) in a ``finally`` block, so the GPU does not stay occupied
    between runs. Stopping the ComfyUI process remains the only guaranteed way to return every
    byte of VRAM to the driver; see Run-EidolonTest.ps1's -StopComfyUI switch.

    ``on_files``, when given, is called with each batch of files this run saves into ``output_dir``
    while it runs (matched by mtime against the run's own start time, so earlier runs' leftovers are
    never reported), letting a UI show the sheet and cut-outs during the 3D stages.
    """
    if not comfy_alive(base_url):
        raise PipelineError("ComfyUI is not running. Start it from the app or the Start ComfyUI shortcut.")

    try:
        if resolution is not None:
            workflow = apply_resolution(workflow, resolution)
        workflow = apply_controlnet(workflow, controlnet_strength, controlnet_end_percent)

        in_dir = Path(input_dir) if input_dir is not None else output_dir.parent / "input"
        wireframe_meta: Optional[Path] = None
        if wireframe_files is not None:
            strip, wireframe_meta = wireframe_files
        elif pose_params is not None:
            strip, wireframe_meta = generate_wireframe(pose_params, in_dir, python_exe)
        if wireframe_meta is not None and "41" in workflow:  # point the ControlNet hint at the strip
            workflow["41"]["inputs"]["image"] = strip.name

        patched, seeds = patch_workflow(workflow, positive, negative, seed)
        prompt_id, outputs = _queue_and_wait(base_url, patched, output_dir, cancel, on_progress, timeout_secs,
                                             on_files=on_files)

        glbs, images = _collect_files(outputs, output_dir)
        if not glbs:
            raise PipelineError("ComfyUI finished but did not produce a 3D model file.")
        head_files: list[Path] = []
        if wireframe_meta is not None:
            sheet = find_sheet_image(outputs, output_dir)
            if sheet is None or not sheet.is_file():
                raise PipelineError("ComfyUI finished but the saved turnaround sheet to crop was not found.")
            try:
                head_files = crop_heads(sheet, wireframe_meta, output_dir)
            except HeadCropError as exc:
                raise PipelineError(f"The head crops failed: {exc}") from exc

        result = RunResult(prompt_id, seeds, glbs, images, head_files)
        if run_head_pass:
            _run_head_pass(
                base_url, result, output_dir, in_dir, cancel, on_progress,
                head_timeout_secs if head_timeout_secs is not None else max(timeout_secs, HEAD_PASS_MIN_TIMEOUT_SECS),
                seed=seed, octree_resolution=head_octree_resolution, workflow_path=head_workflow_path,
                on_files=on_files,
            )
        if merge_head:
            if not result.head_glb_files:
                raise PipelineError(
                    "Merging the head onto the body needs the high-octree head pass; run it with --head-pass."
                )
            _run_merge(result, force_python_merge, body_cut_height, head_cut_height, blend_radius, blender_path,
                       head_scale_multiplier)
        return result
    finally:
        free_memory(base_url)  # covers failures before/after queueing too; best effort, never raises

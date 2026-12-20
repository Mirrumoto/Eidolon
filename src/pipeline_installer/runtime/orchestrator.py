"""Talks to ComfyUI: patches the workflow, queues it, waits, and reports failures honestly."""
from __future__ import annotations

import json
import random
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .progress import ProgressTracker, Snapshot, fmt_duration, parse_message
from .prompts import DEFAULT_CANVAS
from .websocket import WebSocket, WebSocketError

CLIENT_ID = str(uuid.uuid4())
SAMPLER_ORDER = ("25", "19_7")  # 2D image sampler, then 3D sampler
CLIP_TYPES = ("CLIPTextEncode", "CLIPTextEncodeSDXL")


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


def _http_json(url: str, payload: Optional[dict] = None, timeout: int = 60) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def comfy_alive(base_url: str) -> bool:
    try:
        _http_json(f"{base_url}/system_stats", timeout=3)
        return True
    except Exception:
        return False


def free_memory(base_url: str) -> None:
    try:
        _http_json(f"{base_url}/free", {"unload_models": True, "free_memory": True}, timeout=30)
    except Exception:
        pass  # best effort; the job result matters more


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


def patch_workflow(wf: dict, positive: str, negative: str, seed: Optional[int] = None) -> tuple[dict, dict[str, int]]:
    """Inject prompts and give each sampler its own seed (2D = seed, 3D = seed + 1)."""
    wf = json.loads(json.dumps(wf))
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

    pos_id, neg_id = find_prompt_nodes(wf)
    if not pos_id or not neg_id:
        raise PipelineError("The workflow has no positive/negative prompt nodes.")
    wf[pos_id]["inputs"]["text"] = positive
    wf[neg_id]["inputs"]["text"] = negative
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
) -> RunResult:
    report = on_progress or (lambda _s: None)
    if not comfy_alive(base_url):
        raise PipelineError("ComfyUI is not running. Start it from the app or the Start ComfyUI shortcut.")

    if resolution is not None:
        workflow = apply_resolution(workflow, resolution)
    patched, seeds = patch_workflow(workflow, positive, negative, seed)
    ws = _open_progress_socket(base_url)  # connect first so no early message is missed
    try:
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
                history = _http_json(f"{base_url}/history/{prompt_id}", timeout=30)
                if prompt_id in history:
                    entry = history[prompt_id]
                    error = _history_error(entry)
                    if error:
                        raise PipelineError(error)
                    if entry.get("status", {}).get("completed", True):
                        glbs, images = _collect_files(entry.get("outputs", {}), output_dir)
                        if not glbs:
                            raise PipelineError("ComfyUI finished but did not produce a 3D model file.")
                        tracker.handle({"type": "execution_success", "data": {"prompt_id": prompt_id}})
                        report(tracker.snapshot())
                        return RunResult(prompt_id, seeds, glbs, images)

            if now - last_alive >= 6.0:  # heartbeat: tell a slow job apart from a crashed server
                last_alive = now
                alive_failures = 0 if comfy_alive(base_url) else alive_failures + 1
                if alive_failures >= 3:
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

"""Turns ComfyUI progress messages into a human-readable stage list, percentage and time left."""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# key, label shown to the user, rough share of total time
PHASES: list[tuple[str, str, float]] = [
    ("load2d", "Loading the image model", 6),
    ("prompt", "Reading your description", 3),
    ("sample2d", "Drawing the character sheet", 30),
    ("decode2d", "Finishing the image", 3),
    ("cutout", "Cutting out the characters", 5),
    ("split", "Splitting into front, side and back views", 2),
    ("load3d", "Loading the 3D model", 6),
    ("analyze", "Analyzing the three views", 3),
    ("sample3d", "Building the 3D shape", 25),
    ("decode3d", "Decoding the 3D volume", 12),
    ("mesh", "Creating the mesh", 3),
    ("save", "Saving your files", 2),
]
PHASE_LABEL = {k: label for k, label, _ in PHASES}
PHASE_WEIGHT = {k: w for k, _, w in PHASES}

ID_PHASE = {"25": "sample2d", "19_7": "sample3d", "26": "decode2d", "36": "load2d", "19_3": "load3d", "19_4": "load3d"}
CLASS_PHASE = {
    "UNETLoader": "load2d", "CheckpointLoaderSimple": "load2d", "CLIPLoader": "load2d", "VAELoader": "load2d",
    "ControlNetLoader": "load2d", "ModelPatchLoader": "load2d", "SetUnionControlNetType": "load2d",
    "LoadImage": "load2d", "EmptyLatentImage": "load2d",
    "CLIPTextEncode": "prompt", "ControlNetApplyAdvanced": "prompt", "ZImageFunControlnet": "prompt",
    "VAEDecode": "decode2d",
    "LoadBackgroundRemovalModel": "cutout", "RemoveBackground": "cutout", "EmptyImage": "cutout", "ImageCompositeMasked": "cutout",
    # The bundled workflows' SaveImage nodes (28-31) save the cut-out sheet and the split views right
    # after the 2D pass, long before the 3D decode/mesh; counting them in "save" made Stage 12 light up
    # early. Only SaveGLB (the last node of every bundled workflow) belongs to "save".
    "AutoSplitThreeViewsByMask": "split", "SaveImage": "split",
    "ImageOnlyCheckpointLoader": "load3d", "EmptyLatentHunyuan3Dv2": "load3d",
    "CLIPVisionEncode": "analyze", "Hunyuan3Dv2ConditioningMultiView": "analyze",
    "VAEDecodeHunyuan3D": "decode3d", "VoxelToMesh": "mesh", "SaveGLB": "save",
}
IDLE_NOTE_AFTER_S = 20


@dataclass
class Snapshot:
    fraction: Optional[float]  # None when only time-based status is available
    stage_index: int
    stage_count: int
    stage_label: str
    detail: str
    elapsed_s: float
    idle_s: float
    stages: list[tuple[str, str]] = field(default_factory=list)  # (label, done | active | pending)
    note: str = ""

    @property
    def headline(self) -> str:
        if self.stage_count:
            return f"Stage {self.stage_index} of {self.stage_count}: {self.stage_label}"
        return self.stage_label or "Working..."


def fmt_duration(seconds: float) -> str:
    s = int(max(0, round(seconds)))
    return f"{s // 60}:{s % 60:02d}" if s >= 60 else f"{s} s"


def phase_of(node_id: str, class_type: str) -> Optional[str]:
    return ID_PHASE.get(node_id) or CLASS_PHASE.get(class_type)


class ProgressTracker:
    def __init__(self, workflow: dict[str, Any], prompt_id: Optional[str] = None, clock: Callable[[], float] = time.monotonic):
        self.prompt_id = prompt_id
        self.clock = clock
        self.started = clock()
        self.last_update = self.started
        self.node_phase: dict[str, str] = {}
        for nid, node in workflow.items():
            phase = phase_of(nid, node.get("class_type", ""))
            if phase:
                self.node_phase[nid] = phase
        counts: dict[str, int] = {}
        for p in self.node_phase.values():
            counts[p] = counts.get(p, 0) + 1
        self.node_weight = {nid: PHASE_WEIGHT[p] / counts[p] for nid, p in self.node_phase.items()}
        self.phases = [k for k, _, _ in PHASES if k in counts]
        self.frac: dict[str, float] = {}
        self.current: Optional[str] = None
        self.steps: dict[str, tuple[float, float]] = {}  # node -> (value, max)
        self.samples: dict[str, deque[tuple[float, float]]] = {}
        self.finished = False

    # -- events ---------------------------------------------------------------
    def handle(self, message: dict[str, Any]) -> bool:
        kind, data = message.get("type"), message.get("data") or {}
        pid = data.get("prompt_id")
        if self.prompt_id and pid and pid != self.prompt_id:
            return False
        now = self.clock()

        if kind == "execution_cached":
            for nid in data.get("nodes", []):
                self.frac[str(nid)] = 1.0
        elif kind == "executing":
            node = data.get("node")
            if node is None:
                self.finished = True
                self.frac = {n: 1.0 for n in self.node_phase}
            else:
                self._set_current(str(node))
        elif kind == "progress":
            self._progress(str(data.get("node", "")), data.get("value", 0), data.get("max", 0), now)
        elif kind == "progress_state":
            for nid, st in (data.get("nodes") or {}).items():
                state = st.get("state")
                if state == "finished":
                    self.frac[str(nid)] = 1.0
                elif state == "running":
                    self._set_current(str(nid))
                    self._progress(str(nid), st.get("value", 0), st.get("max", 0), now)
        elif kind == "execution_success":
            self.finished = True
            self.frac = {n: 1.0 for n in self.node_phase}
        else:
            return False
        self.last_update = now
        return True

    def _set_current(self, node: str) -> None:
        if self.current and self.current != node:
            self.frac[self.current] = 1.0  # ComfyUI runs one node at a time
        self.current = node

    def _progress(self, node: str, value: float, maximum: float, now: float) -> None:
        if not node or not maximum:
            return
        self.frac[node] = min(1.0, float(value) / float(maximum))
        self.steps[node] = (float(value), float(maximum))
        buf = self.samples.setdefault(node, deque(maxlen=8))
        if not buf or buf[-1][1] != value:
            buf.append((now, float(value)))

    # -- reporting ----------------------------------------------------------------
    def _phase_state(self, phase: str) -> str:
        nodes = [n for n, p in self.node_phase.items() if p == phase]
        if all(self.frac.get(n, 0) >= 1.0 for n in nodes):
            return "done"
        if any(self.frac.get(n, 0) > 0 for n in nodes) or (self.current and self.node_phase.get(self.current) == phase):
            return "active"
        return "pending"

    def _eta(self, node: str) -> Optional[float]:
        buf = self.samples.get(node)
        value, maximum = self.steps.get(node, (0, 0))
        if not buf or len(buf) < 2 or maximum < 5:
            return None
        (t0, v0), (t1, v1) = buf[0], buf[-1]
        if v1 <= v0:
            return None
        return (maximum - value) * (t1 - t0) / (v1 - v0)

    def snapshot(self) -> Snapshot:
        now = self.clock()
        total = sum(self.node_weight.values()) or 1.0
        done = sum(w * self.frac.get(n, 0.0) for n, w in self.node_weight.items())
        states = [(PHASE_LABEL[p], self._phase_state(p)) for p in self.phases]

        active_phase = self.node_phase.get(self.current) if self.current else None
        if active_phase is None:
            active_phase = next((p for p in self.phases if self._phase_state(p) == "active"), None)
        if active_phase is None:
            active_phase = next((p for p in self.phases if self._phase_state(p) == "pending"), None)
        label = PHASE_LABEL.get(active_phase, "Starting...") if not self.finished else "Done"

        completed = sum(1 for _l, s in states if s == "done")
        index = min(completed + 1, len(self.phases)) if not self.finished else len(self.phases)

        detail_parts: list[str] = []
        if self.current in self.steps:
            value, maximum = self.steps[self.current]
            detail_parts.append(f"step {int(value)} of {int(maximum)}")
            eta = self._eta(self.current)
            if eta is not None:
                detail_parts.append(f"about {fmt_duration(eta)} left in this stage")
        elapsed = now - self.started
        detail_parts.append(f"{fmt_duration(elapsed)} elapsed")

        idle = now - self.last_update
        note = ""
        if not self.finished and idle >= IDLE_NOTE_AFTER_S:
            note = (f"No new update for {fmt_duration(idle)}. ComfyUI is still running; loading large models from disk "
                    "or a heavy step can take a minute.")
        return Snapshot(done / total, index, len(self.phases), label, " · ".join(detail_parts), elapsed, idle, states, note)


def parse_message(text: str) -> Optional[dict[str, Any]]:
    try:
        msg = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return msg if isinstance(msg, dict) else None

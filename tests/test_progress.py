import base64
import hashlib
import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pipeline_installer.paths import assets_path
from pipeline_installer.runtime import orchestrator as orch
from pipeline_installer.runtime.progress import PHASES, ProgressTracker, fmt_duration
from pipeline_installer.runtime.websocket import WebSocket, WebSocketError

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def load_wf(name):
    return json.loads(assets_path("workflows", name).read_text(encoding="utf-8"))


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def msg(kind, **data):
    return {"type": kind, "data": data}


# -- tracker --------------------------------------------------------------------------
@pytest.mark.parametrize("fname", ["chroma.json", "zimage.json", "sdxl.json"])
def test_every_node_is_mapped_to_a_phase_for_all_workflows(fname):
    wf = load_wf(fname)
    tracker = ProgressTracker(wf)
    unmapped = [f"{n}:{v['class_type']}" for n, v in wf.items() if n not in tracker.node_phase]
    assert unmapped == []
    assert {k for k, _, _ in PHASES} == set(tracker.phases)  # all 12 stages exist in every workflow


def test_fraction_grows_and_reports_stage_and_steps():
    clock = Clock()
    t = ProgressTracker(load_wf("chroma.json"), "p1", clock)
    s = t.snapshot()
    assert s.fraction == 0 and s.stage_index == 1 and s.stage_count == 12

    t.handle(msg("executing", node="21", prompt_id="p1"))
    assert t.snapshot().stage_label == "Loading the image model"

    for value in (1, 2, 3):
        clock.t += 2.0
        t.handle(msg("progress_state", prompt_id="p1", nodes={"25": {"state": "running", "value": value, "max": 35}}))
    s = t.snapshot()
    assert s.stage_label == "Drawing the character sheet" and "step 3 of 35" in s.detail
    assert "about" in s.detail and "left in this stage" in s.detail  # 32 steps at 2 s each ~ 1:04
    assert 0 < s.fraction < 0.5
    assert dict(s.stages)["Drawing the character sheet"] == "active"
    assert dict(s.stages)["Reading your description"] in ("pending", "done", "active")


def test_stage_counter_counts_finished_stages():
    t = ProgressTracker(load_wf("sdxl.json"), "p")
    before = t.snapshot().stage_index
    for nid in ("21", "40", "41", "24"):  # everything in the "load" stage
        t.handle(msg("progress_state", prompt_id="p", nodes={nid: {"state": "finished", "value": 1, "max": 1}}))
    after = t.snapshot()
    assert dict(after.stages)["Loading the image model"] == "done" and after.stage_index == before + 1


def test_cached_nodes_count_as_done():
    t = ProgressTracker(load_wf("chroma.json"), "p")
    t.handle(msg("execution_cached", prompt_id="p", nodes=list(t.node_phase)))
    assert t.snapshot().fraction == pytest.approx(1.0)


def test_save_image_does_not_open_the_save_stage_before_the_3d_pass():
    """The bundled SaveImage nodes (28-31) run right after the 2D split, long before decode3d/mesh.

    Stage 12 ("Saving your files") must stay pending through the whole 3D pass and only light up
    when SaveGLB (node 10, the last node of every bundled workflow) actually starts.
    """
    t = ProgressTracker(load_wf("chroma.json"), "p")
    # The whole 2D half finishes: loaders, prompts, sampling, decode, cut-out and the split views.
    two_d = ("21", "34", "35", "36", "40", "43", "41", "24", "22", "23", "42", "25", "26",
             "27:14", "27:13", "27:17", "27:18", "28", "27:19", "29", "30", "31")
    for nid in two_d:
        t.handle(msg("progress_state", prompt_id="p", nodes={nid: {"state": "finished", "value": 1, "max": 1}}))
    states = dict(t.snapshot().stages)
    assert states["Splitting into front, side and back views"] == "done"
    assert states["Saving your files"] == "pending"  # SaveImage nodes must not mark stage 12 active
    assert t.snapshot().stage_index <= 7  # the counter is still in the 3D half of the run

    # The 3D half finishes; now SaveGLB runs and stage 12 becomes active.
    three_d = ("19_1", "19_3", "19_4", "19_13", "19_14", "19_15", "19_6", "19_7", "19_8", "19_9")
    for nid in three_d:
        t.handle(msg("progress_state", prompt_id="p", nodes={nid: {"state": "finished", "value": 1, "max": 1}}))
    assert dict(t.snapshot().stages)["Saving your files"] == "pending"
    t.handle(msg("executing", node="10", prompt_id="p"))
    assert dict(t.snapshot().stages)["Saving your files"] == "active"


def test_other_prompts_are_ignored():
    t = ProgressTracker(load_wf("chroma.json"), "mine")
    assert t.handle(msg("executing", node="25", prompt_id="someone-else")) is False
    assert t.snapshot().fraction == 0


def test_success_finishes_everything():
    t = ProgressTracker(load_wf("chroma.json"), "p")
    t.handle(msg("execution_success", prompt_id="p"))
    s = t.snapshot()
    assert s.fraction == pytest.approx(1.0) and s.stage_index == s.stage_count and s.stage_label == "Done"
    assert all(state == "done" for _l, state in s.stages)


def test_idle_note_appears_when_quiet():
    clock = Clock()
    t = ProgressTracker(load_wf("chroma.json"), "p", clock)
    t.handle(msg("executing", node="21", prompt_id="p"))
    clock.t += 5
    assert t.snapshot().note == ""
    clock.t += 30
    s = t.snapshot()
    assert "No new update for 35 s" in s.note and "still running" in s.note
    t.handle(msg("executing", node="22", prompt_id="p"))
    assert t.snapshot().note == ""


def test_fmt_duration():
    assert fmt_duration(8) == "8 s" and fmt_duration(75) == "1:15" and fmt_duration(-3) == "0 s"


# -- websocket frames -----------------------------------------------------------------------
def frame(payload: bytes, opcode=1, fin=True):
    n = len(payload)
    head = bytes([(0x80 if fin else 0) | opcode])
    if n < 126:
        head += bytes([n])
    elif n < 65536:
        head += bytes([126]) + struct.pack(">H", n)
    else:
        head += bytes([127]) + struct.pack(">Q", n)
    return head + payload


def raw_socket_with(buf: bytes) -> WebSocket:
    ws = WebSocket.__new__(WebSocket)
    ws._buf, ws._frag_op, ws._frag = buf, 0, b""

    class Dummy:
        sent = []

        def settimeout(self, _t):
            pass

        def recv(self, _n):
            raise __import__("socket").timeout()

        def sendall(self, data):
            self.sent.append(data)

    ws._sock = Dummy()
    return ws


def test_ws_parses_text_fragments_and_large_frames():
    big = b"x" * 70000
    ws = raw_socket_with(frame(b"hel", 1, fin=False) + frame(b"lo", 0) + frame(big, 1))
    assert ws.recv_text(0.01) == "hello"
    assert ws.recv_text(0.01) == big.decode()
    assert ws.recv_text(0.01) is None  # nothing left: times out cleanly


def test_ws_keeps_partial_frame_until_rest_arrives():
    data = frame(b'{"a": 1}')
    ws = raw_socket_with(data[:4])
    assert ws.recv_text(0.01) is None
    ws._buf += data[4:]
    assert ws.recv_text(0.01) == '{"a": 1}'


def test_ws_answers_ping_and_skips_binary():
    ws = raw_socket_with(frame(b"abc", 9) + frame(b"\x00\x01", 2) + frame(b"after"))
    assert ws.recv_text(0.01) == "after"
    assert ws._sock.sent and ws._sock.sent[0][0] == 0x8A  # masked pong


def test_ws_close_raises():
    with pytest.raises(WebSocketError):
        raw_socket_with(frame(b"", 8)).recv_text(0.01)


# -- end to end against a fake ComfyUI with a websocket -----------------------------------------
class FakeComfy(BaseHTTPRequestHandler):
    history: dict = {}
    final_history: dict = {}
    ws_events: list = []

    def log_message(self, *a):
        pass

    def _json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/ws") and self.headers.get("Upgrade", "").lower() == "websocket":
            accept = base64.b64encode(hashlib.sha1((self.headers["Sec-WebSocket-Key"] + GUID).encode()).digest()).decode()
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept)
            self.end_headers()
            for ev in FakeComfy.ws_events:
                self.wfile.write(frame(json.dumps(ev).encode()))
                self.wfile.flush()
                time.sleep(0.05)
            FakeComfy.history = FakeComfy.final_history  # the job "finishes" after the last event
            time.sleep(4)
            return
        self._json(self.history if self.path.startswith("/history/") else {})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._json({"prompt_id": "abc"} if self.path == "/prompt" else {})


@pytest.fixture()
def comfy():
    FakeComfy.history = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeComfy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_run_pipeline_reports_live_stages(comfy, tmp_path):
    FakeComfy.ws_events = [
        msg("execution_start", prompt_id="abc"),
        msg("executing", node="21", prompt_id="abc"),
        msg("progress_state", prompt_id="abc", nodes={"25": {"state": "running", "value": 10, "max": 35}}),
        msg("progress_state", prompt_id="abc", nodes={"25": {"state": "running", "value": 30, "max": 35}}),
        msg("progress_state", prompt_id="abc", nodes={"19_7": {"state": "running", "value": 5, "max": 50}}),
    ]
    FakeComfy.final_history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []},
                                       "outputs": {"10": {"3d": [{"filename": "m.glb", "subfolder": "3d", "type": "output"}]}}}}
    snaps = []
    result = orch.run_pipeline(comfy, load_wf("chroma.json"), "p", "n", tmp_path, seed=1, on_progress=snaps.append)

    assert result.glb_files == [tmp_path / "3d" / "m.glb"]
    labels = [s.stage_label for s in snaps]
    assert "Drawing the character sheet" in labels and "Building the 3D shape" in labels
    assert any("step 30 of 35" in s.detail for s in snaps)
    fractions = [s.fraction for s in snaps if s.fraction is not None]
    assert fractions == sorted(fractions) and fractions[-1] == pytest.approx(1.0)
    assert snaps[-1].stage_index == snaps[-1].stage_count


def test_run_pipeline_without_websocket_shows_elapsed_time(tmp_path):
    class Plain(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            done = {"abc": {"status": {"status_str": "success", "completed": True}, "outputs": {"10": {"3d": [{"filename": "m.glb", "subfolder": "", "type": "output"}]}}}}
            self._json(done if self.path.startswith("/history/") else {})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self._json({"prompt_id": "abc"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Plain)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    snaps = []
    try:
        orch.run_pipeline(f"http://127.0.0.1:{server.server_port}", load_wf("sdxl.json"), "p", "n", tmp_path, on_progress=snaps.append)
    finally:
        server.shutdown()
    assert snaps and snaps[-1].fraction == pytest.approx(1.0)
    assert any(s.fraction is None and "elapsed" in s.detail for s in snaps) or len(snaps) == 1

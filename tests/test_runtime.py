import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw

from pipeline_installer import system_integration as si
from pipeline_installer.commands import parse_vulkan_devices, pick_by_name
from pipeline_installer.config import CONFIG_NAME, GpuChoice, InstallConfig, LlmConfig
from pipeline_installer.manifest import Manifest
from pipeline_installer.paths import assets_path
from pipeline_installer.runtime import headcrop
from pipeline_installer.runtime import merge_head_body as mhb
from pipeline_installer.runtime import orchestrator as orch
from pipeline_installer.runtime import outputs
from pipeline_installer.runtime.llm import LlmClient, LlmError, LlmHttpError, is_unavailable, parse_spec
from pipeline_installer.runtime.prompts import (
    BASELINE_NEGATIVE, EXAMPLE_SPEC, CharacterSpec, PoseParams, build_prompts, clean_positive, compose_positive,
    default_rule_state, example_prompts, example_subject, find_conflicts, subject_from_spec,
)
from pipeline_installer.updates import diff_manifests
from pipeline_installer.validate import check_canvas, validate_head_workflow, validate_workflow

WORKFLOWS = {"chroma": "chroma.json", "zimage": "zimage.json", "sdxl": "sdxl.json"}


@pytest.fixture(scope="module")
def manifest():
    return Manifest.load()


def load_wf(name):
    return json.loads(assets_path("workflows", name).read_text(encoding="utf-8"))


# -- prompts ------------------------------------------------------------------
def test_prompts_follow_agents_rules():
    pos, neg = example_prompts("t5")
    assert pos.startswith("character turnaround sheet containing exactly three full-body figures")
    assert pos.endswith("strictly three figures total, nothing else in frame")
    assert '"' not in pos and '"' not in neg
    assert neg == BASELINE_NEGATIVE
    assert "tied up in a tight high bun or ponytail" in pos


def test_clean_positive_strips_negation_and_buzzwords():
    out = clean_positive('a "lifelike" soldier, no helmet, glossy grey bodysuit, wearing boots')
    assert "no helmet" not in out and "lifelike" not in out and "grey" not in out and "bodysuit" not in out
    assert '"' not in out and "boots" in out


def test_prompt_uses_workflow_canvas():
    spec = CharacterSpec.from_dict(EXAMPLE_SPEC)
    assert "across the 1536x1024 frame" in build_prompts(spec, "t5", (1536, 1024))[0]
    assert "across the 1152x768 frame" in build_prompts(spec, "t5", (1152, 768))[0]
    assert orch.workflow_canvas(load_wf("chroma.json")) == (1536, 1024)
    assert orch.workflow_canvas(load_wf("sdxl.json")) == (1152, 768)


def test_canvas_mismatch_is_caught():
    wf = load_wf("sdxl.json")
    assert check_canvas(wf) == []
    wf["27:17"]["inputs"]["width"] = 1536
    assert "canvas mismatch" in check_canvas(wf)[0]


def test_sdxl_has_own_native_canvas():
    wf = load_wf("sdxl.json")
    assert (wf["24"]["inputs"]["width"], wf["24"]["inputs"]["height"]) == (1152, 768)
    assert wf["41"]["inputs"]["image"] == "3view_wireframe_1536x1024.png"  # ControlNet rescales the hint


def test_extra_negative_is_appended():
    _, neg = build_prompts(CharacterSpec("a man", "stocky", "a red shirt", "black", "tattoos, scars"), "t5")
    assert neg.endswith("tattoos, scars")


def test_sdxl_prompt_is_shorter():
    spec = CharacterSpec.from_dict({"description": "a man", "build": "stocky", "outfit": "a red shirt", "hair_color": "black"})
    assert len(build_prompts(spec, "sdxl")[0]) < len(build_prompts(spec, "t5")[0])


# -- subject / rule composition --------------------------------------------------
def test_subject_from_spec_fills_the_character_slots():
    spec = CharacterSpec.from_dict(EXAMPLE_SPEC)
    assert subject_from_spec(spec) == example_subject()
    assert "wearing" in example_subject() and "character turnaround sheet" not in example_subject()
    assert subject_from_spec(CharacterSpec("", "", "", "")) == ""


def test_compose_positive_with_every_rule_on_equals_build_prompts():
    # The whole point of the split: with the default rule state the composed prompt is the old
    # full prompt byte for byte, for both prompt styles and either canvas.
    spec = CharacterSpec.from_dict(EXAMPLE_SPEC)
    hair = EXAMPLE_SPEC["hair_color"]
    for style, canvas in (("t5", (1536, 1024)), ("t5", (1152, 768)), ("sdxl", (1152, 768))):
        composed = compose_positive(example_subject(), default_rule_state(), style, canvas, hair)
        assert composed == build_prompts(spec, style, canvas)[0]


def test_compose_positive_drops_the_clauses_of_disabled_rules():
    rules = default_rule_state()
    rules["skin"] = False
    rules["framing"] = False
    out = compose_positive(example_subject(), rules, "t5", (1536, 1024), EXAMPLE_SPEC["hair_color"])
    assert "matte fabric" not in out and "visible skin pores" not in out  # skin rule gone
    assert "character turnaround sheet" not in out and "1536x1024 frame" not in out  # framing rule gone
    assert "a woman in her late twenties" in out  # the subject itself is never touched
    assert "tied up in a tight high bun" in out  # rules still on keep their clauses


def test_compose_positive_never_duplicates_boilerplate_already_in_the_subject():
    # A pasted full prompt (or an assistant write-back) must not make the composed prompt repeat itself.
    spec = CharacterSpec.from_dict(EXAMPLE_SPEC)
    pasted = build_prompts(spec, "t5", (1536, 1024))[0]
    out = compose_positive(pasted, default_rule_state(), "t5", (1536, 1024), EXAMPLE_SPEC["hair_color"])
    assert out.count("matte fabric") == 1
    assert out.count("character turnaround sheet") == 1
    assert out.count("tied up in a tight high bun") == 1
    assert out.count("flat even shadowless overcast studio lighting") == 1


def test_find_conflicts_flags_a_nude_subject_against_the_skin_rule():
    assert find_conflicts("a fully nude figure", default_rule_state())  # skin rule on: clash reported
    rules = default_rule_state()
    rules["skin"] = False
    assert find_conflicts("a fully nude figure", rules) == []  # rule off: nothing to clash with
    assert find_conflicts(example_subject(), default_rule_state()) == []  # a normal subject stays quiet


# -- LLM client ----------------------------------------------------------------
def test_parse_spec_roundtrip():
    spec = parse_spec('noise {"description":"a woman","build":"slim","outfit":"a red top","hair_color":"black","extra_negative":""} end')
    assert spec.description == "a woman" and spec.hair_color == "black"


@pytest.mark.parametrize("bad", ["", "no json", '{"description": ""}', "{broken"])
def test_parse_spec_rejects_bad(bad):
    with pytest.raises(LlmError):
        parse_spec(bad)


def test_llm_messages_include_previous():
    msgs = LlmClient("http://x").build_messages("make her taller", CharacterSpec("a woman", "slim", "a top", "black"))
    assert [m["role"] for m in msgs] == ["system", "assistant", "user"]
    assert "a woman" in msgs[1]["content"]


# -- structured spec: pose params, lighting, parser robustness ---------------------------
GOOD_SPEC_JSON = json.dumps({
    "description": "a woman", "build": "slim", "outfit": "a red top", "hair_color": "black",
    "extra_negative": "",
    "pose_params": {"height_scale": 0.9, "head_count": 6.8, "shoulder_width": 0.9,
                    "hip_width": 1.1, "stance_width": 0.85, "elbow_flare": 0.1},
})


def test_pose_params_defaults_match_generator():
    p = PoseParams()
    assert (p.height_scale, p.head_count, p.shoulder_width) == (0.95, 7.0, 1.0)
    assert (p.hip_width, p.stance_width, p.elbow_flare) == (1.0, 1.0, 0.05)


def test_pose_params_coerce_and_clamp():
    p = PoseParams.from_dict({"height_scale": "1.9", "head_count": 6.8, "elbow_flare": -4})
    assert p.height_scale == 1.05 and p.head_count == 6.8 and p.elbow_flare == -0.5
    assert PoseParams.from_dict({}).to_dict() == PoseParams().to_dict()  # missing keys keep defaults
    assert PoseParams.from_dict("not a dict").head_count == 7.0


def test_parse_spec_handles_markdown_fences():
    spec = parse_spec("Here you go:\n```json\n" + GOOD_SPEC_JSON + "\n```\nLet me know if you want changes!")
    assert spec.description == "a woman" and spec.pose_params.head_count == 6.8


def test_parse_spec_rejects_non_numeric_pose_params():
    with pytest.raises(LlmError, match="pose parameters"):
        parse_spec('{"description": "x", "pose_params": {"head_count": "tall"}}')


def test_lighting_is_enforced_in_both_prompt_styles():
    pos, neg = example_prompts("t5")
    assert "flat even shadowless overcast studio lighting" in pos
    assert "clean natural albedo colors" in pos and "no rim light" in pos and "no harsh nose or cheek shadows" in pos
    assert "dramatic key light" in neg and "harsh nose shadow" in neg and "harsh cheek shadow" in neg
    sdxl_pos, _ = example_prompts("sdxl")
    assert "flat even shadowless overcast studio lighting" in sdxl_pos


class FakeLlm(BaseHTTPRequestHandler):
    replies: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        content = FakeLlm.replies.pop(0) if FakeLlm.replies else "{}"
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def fake_llm():
    server = HTTPServer(("127.0.0.1", 0), FakeLlm)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_extract_spec_retries_once_on_bad_output(fake_llm):
    FakeLlm.replies = ["Sure! Here is a knight without any JSON.", GOOD_SPEC_JSON]
    spec = LlmClient(fake_llm).extract_spec("make a woman")
    assert spec.pose_params.head_count == 6.8 and spec.description == "a woman"


def test_extract_spec_fails_loudly_after_two_bad_answers(fake_llm):
    FakeLlm.replies = ["no json here", "still no json"]
    with pytest.raises(LlmError, match="expected fields"):
        LlmClient(fake_llm).extract_spec("make a woman")


def _error_server(status: int, body: bytes) -> HTTPServer:
    """A local server that answers every POST with the given status and raw body."""

    class ErrorLlm(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), ErrorLlm)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_http_error_carries_status_and_body_snippet():
    server = _error_server(500, b'{"error": "model overloaded"}')
    try:
        with pytest.raises(LlmError) as info:
            LlmClient(f"http://127.0.0.1:{server.server_port}").extract_spec("make a woman")
        assert isinstance(info.value, LlmHttpError) and info.value.status == 500
        assert "HTTP 500" in str(info.value) and "model overloaded" in str(info.value)
        assert not is_unavailable(str(info.value))  # a rejected request must never trigger the restart loop
    finally:
        server.shutdown()


def test_http_error_tolerates_empty_and_binary_bodies():
    for status, body in ((400, b""), (422, b"\x00\xff binary junk"), (503, b"x" * 5000)):
        server = _error_server(status, body)
        try:
            with pytest.raises(LlmError) as info:
                LlmClient(f"http://127.0.0.1:{server.server_port}").extract_spec("make a woman")
            assert f"HTTP {status}" in str(info.value) and not is_unavailable(str(info.value))
            assert len(str(info.value)) < 400  # the body snippet stays capped, never floods the chat log
        finally:
            server.shutdown()


def test_is_unavailable_stays_strict_for_connection_failures():
    assert is_unavailable("The language model did not respond: connection refused")
    assert not is_unavailable("HTTP 400 from the language model: prompt too long")
    assert not is_unavailable("HTTP 500 from the language model")


# -- dynamic OpenPose wireframe + head crops ----------------------------------------------
def test_generate_wireframe_writes_strip_and_meta(tmp_path):
    input_dir = tmp_path / "input"
    strip, meta = orch.generate_wireframe(PoseParams(head_count=6.8, shoulder_width=0.9), input_dir)
    assert strip.name == "3view_wireframe_1536x1024.png" and strip.is_file()
    assert meta.is_file()
    data = json.loads(meta.read_text(encoding="utf-8"))
    assert data["canvas"] == {"width": 1536, "height": 1024}
    assert data["config"]["head_count"] == 6.8 and data["config"]["shoulder_width"] == 0.9


def test_crop_heads_writes_1024_white_padded_crops(tmp_path):
    strip, meta = orch.generate_wireframe(PoseParams(head_count=6.8), tmp_path / "input")
    heads = headcrop.crop_heads(strip, meta, tmp_path / "output")
    # Dynamic naming: crops inherit the sheet's stem (head_filename), never a fixed name.
    assert [p.name for p in heads] == [headcrop.head_filename(strip, v) for v in ("front", "side", "back")]
    for path in heads:
        with Image.open(path) as im:
            assert im.size == (1024, 1024)
            px = im.load()
            assert px[2, 2] == (255, 255, 255) and px[1021, 1021] == (255, 255, 255)  # clean padding
            non_white = sum(1 for x in range(0, 1024, 2) for y in range(0, 1024, 2) if px[x, y] != (255, 255, 255))
            assert non_white > 30  # the head skeleton is really inside the crop
            # The crop is upscaled to fill the frame: its longest side spans ~88% of the canvas.
            r, g, b = im.split()
            mask = ImageChops.invert(ImageChops.lighter(ImageChops.lighter(r, g), b))
            x1, y1, x2, y2 = mask.getbbox()
            assert 0.80 <= max(x2 - x1, y2 - y1) / 1024 <= 0.92


def test_crop_heads_scales_meta_boxes_to_a_smaller_sheet(tmp_path):
    strip, meta = orch.generate_wireframe(PoseParams(), tmp_path / "input")
    with Image.open(strip) as im:
        small = tmp_path / "small.png"
        im.convert("RGB").resize((1152, 768)).save(small)  # the SDXL canvas size
    heads = headcrop.crop_heads(small, meta, tmp_path / "out")
    assert all(p.is_file() for p in heads)


def test_crop_heads_fails_loudly_on_bad_meta(tmp_path):
    strip, _ = orch.generate_wireframe(PoseParams(), tmp_path / "input")
    bad = tmp_path / "bad.json"
    bad.write_text('{"panels": [{"view": "front"}]}', encoding="utf-8")
    with pytest.raises(headcrop.HeadCropError):
        headcrop.crop_heads(strip, bad, tmp_path / "out")


def _figure_sheet(top: int, ground: int, size=(1536, 1024)) -> Image.Image:
    """White cut-out sheet with three simple figures (head, neck, shoulders, body) between ``top`` and ``ground``."""
    sheet = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(sheet)
    figure = ground - top
    for cx in (size[0] // 6, size[0] // 2, size[0] * 5 // 6):
        head = round(figure / 7.5)
        draw.ellipse([cx - head // 2, top, cx + head // 2, top + head], fill=(190, 140, 120))
        draw.rectangle([cx - head // 6, top + head, cx + head // 6, top + round(head * 1.4)], fill=(190, 140, 120))
        draw.rectangle([cx - round(head * 1.1), top + round(head * 1.4), cx + round(head * 1.1), ground], fill=(190, 140, 120))
    return sheet


@pytest.mark.parametrize("top,ground", [(10, 930), (34, 984), (130, 900)])
def test_head_crop_anchors_on_the_drawn_crown_not_the_wireframe(tmp_path, top, ground):
    """Whatever height the model drew the figure at, the box starts just above its crown."""
    _strip, meta_path = orch.generate_wireframe(PoseParams(), tmp_path / "input")
    meta = headcrop.load_meta(meta_path)
    figure = ground - top
    boxes = headcrop.head_crop_boxes(_figure_sheet(top, ground), meta)
    meta_head_top = meta["anchors"]["head_top_y"]
    for view, (x1, y1, x2, y2), source in boxes:
        assert source == "silhouette", view
        assert 0 <= top - y1 <= round(headcrop.HEADROOM_FRACTION * figure) + 2, view  # headroom, crown never cut
        meta_panel = next(p for p in meta["panels"] if p["view"] == view)
        depth = (meta_panel["head_neck_collarbone_crop"]["bbox"][3] - meta_head_top) / meta["character"]["height_px"]
        assert y2 - top == pytest.approx(depth * figure, abs=3)  # same reach down the drawn figure as the wireframe box


def test_head_crop_keeps_the_wireframe_box_when_the_sheet_is_not_a_cut_out(tmp_path):
    _strip, meta_path = orch.generate_wireframe(PoseParams(), tmp_path / "input")
    meta = headcrop.load_meta(meta_path)
    photo = Image.effect_noise((1536, 1024), 80).convert("RGB")  # no clean background to measure against
    assert {source for _v, _b, source in headcrop.head_crop_boxes(photo, meta)} == {"wireframe"}
    blank = Image.new("RGB", (1536, 1024), "white")
    assert {source for _v, _b, source in headcrop.head_crop_boxes(blank, meta)} == {"wireframe"}
    fixed = headcrop.head_crop_boxes(_figure_sheet(10, 930), meta, dynamic=False)
    assert {source for _v, _b, source in fixed} == {"wireframe"}  # dynamic=False is the old behaviour


def test_crop_heads_frames_the_whole_head_on_a_drifted_sheet(tmp_path):
    _strip, meta_path = orch.generate_wireframe(PoseParams(), tmp_path / "input")
    sheet = tmp_path / "ComfyUI_00001_.png"
    _figure_sheet(10, 930).save(sheet)  # taller than the wireframe: its crown sits above the wireframe's
    heads = headcrop.crop_heads(sheet, meta_path, tmp_path / "out")
    for path in heads:
        with Image.open(path) as im:
            r, g, b = im.split()
            mask = ImageChops.invert(ImageChops.lighter(ImageChops.lighter(r, g), b))
            x1, y1, x2, y2 = mask.getbbox()
            assert y1 > 0 and y1 < 0.2 * 1024  # the crown is inside the frame, near its top
            assert 0.80 <= max(x2 - x1, y2 - y1) / 1024 <= 0.92


def test_head_filename_keeps_the_comfy_counter_suffix():
    # The counter suffix is what keeps repeated runs from overwriting each other's crops.
    assert headcrop.head_filename(Path("ComfyUI_00001_.png"), "front") == "ComfyUI_head_front_00001_.png"
    assert headcrop.head_filename(Path("sheet.png"), "back") == "sheet_head_back.png"  # no counter -> fallback


def test_run_pipeline_with_pose_params_generates_and_crops(fake_comfy, tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    FakeComfy.history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {
        "10": {"3d": [{"filename": "m.glb", "subfolder": "3d", "type": "output"}]},
        "28": {"images": [{"filename": "sheet.png", "subfolder": "", "type": "output"}]}}}}
    # pre-create the turnaround sheet the fake ComfyUI claims to have saved (head blobs on white)
    with Image.new("RGB", (1536, 1024), "white") as im:
        draw = ImageDraw.Draw(im)
        for cx in (256, 768, 1280):
            draw.rectangle([cx - 90, 110, cx + 90, 330], fill=(180, 140, 120))
        im.save(output_dir / "sheet.png")

    result = orch.run_pipeline(
        fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, seed=7,
        pose_params=PoseParams(head_count=6.8), input_dir=tmp_path / "input",
    )
    assert result.glb_files == [output_dir / "3d" / "m.glb"]
    # Dynamic naming: the crops inherit the saved sheet's stem (sheet.png -> sheet_head_*.png).
    assert [p.name for p in result.head_files] == ["sheet_head_front.png", "sheet_head_side.png", "sheet_head_back.png"]
    assert all(p.is_file() for p in result.head_files)
    assert (tmp_path / "input" / "wireframe_meta.json").is_file()  # the generator really ran
    with Image.open(result.head_files[0]) as im:
        assert im.size == (1024, 1024)


def test_run_pipeline_with_a_prerendered_wireframe_skips_the_generator(fake_comfy, tmp_path, monkeypatch):
    from pipeline_installer.runtime.skeleton import Skeleton, write_wireframe

    def forbidden(*a, **k):
        raise AssertionError("the wireframe generator must not run when a strip is supplied")

    monkeypatch.setattr(orch, "generate_wireframe", forbidden)
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    FakeComfy.history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {
        "10": {"3d": [{"filename": "m.glb", "subfolder": "3d", "type": "output"}]},
        "28": {"images": [{"filename": "sheet.png", "subfolder": "", "type": "output"}]}}}}
    with Image.new("RGB", (1152, 768), "white") as im:
        draw = ImageDraw.Draw(im)
        for cx in (192, 576, 960):
            draw.rectangle([cx - 70, 80, cx + 70, 250], fill=(180, 140, 120))
        im.save(output_dir / "sheet.png")

    wireframe = write_wireframe(Skeleton.from_params(PoseParams(head_count=6.5)), (1152, 768), tmp_path / "input")
    result = orch.run_pipeline(
        fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, seed=7, resolution=(1152, 768),
        pose_params=PoseParams(head_count=6.5), wireframe_files=wireframe, input_dir=tmp_path / "input",
    )
    assert FakeComfy.last_prompt["prompt"]["41"]["inputs"]["image"] == "3view_wireframe_1152x768.png"
    assert len(result.head_files) == 3 and all(p.is_file() for p in result.head_files)  # crops come from the supplied meta


# -- ControlNet configuration -------------------------------------------------------------
@pytest.mark.parametrize("fname", sorted(WORKFLOWS.values()))
def test_controlnet_defaults_are_configurable_and_uniform(fname):
    wf = load_wf(fname)
    assert wf["42"]["inputs"]["strength"] == 0.7
    assert wf["42"]["inputs"]["end_percent"] == 0.8


def test_apply_controlnet_override_does_not_mutate_input():
    wf = load_wf("chroma.json")
    patched = orch.apply_controlnet(wf, strength=0.5, end_percent=0.9)
    assert patched["42"]["inputs"]["strength"] == 0.5 and patched["42"]["inputs"]["end_percent"] == 0.9
    assert wf["42"]["inputs"]["strength"] == 0.7  # the input workflow is untouched


def test_pose_params_repoint_the_controlnet_load_image():
    wf = load_wf("chroma.json")
    wf["41"]["inputs"]["image"] = "3view_wireframe_1536x1024.png"  # what run_pipeline sets after generating
    assert wf["41"]["class_type"] == "LoadImage" and wf["42"]["inputs"]["image"] == ["41", 0]


# -- commands -------------------------------------------------------------------
def test_vulkan_parse_and_pick():
    text = "Available devices:\n  Vulkan0: AMD Radeon RX 7900 XT (20464 MiB, 18000 MiB free)\n  Vulkan1: AMD Radeon RX 7900 XT (20464 MiB, 19000 MiB free)\n  Vulkan2: AMD Radeon(TM) Graphics (2048 MiB, 2000 MiB free)\n"
    devices = parse_vulkan_devices(text)
    assert devices[0] == (0, "AMD Radeon RX 7900 XT") and len(devices) == 3
    assert pick_by_name(devices, "AMD Radeon RX 7900 XT", 1) == 1
    assert pick_by_name(devices, "NVIDIA GeForce RTX 4090") is None


# -- workflows ------------------------------------------------------------------
@pytest.mark.parametrize("model_id,fname", WORKFLOWS.items())
def test_workflow_patch_prompts_and_seeds(model_id, fname):
    wf = load_wf(fname)
    patched, seeds = orch.patch_workflow(wf, "POS", "NEG", seed=100)
    assert seeds == {"25": 100, "19_7": 101}
    assert patched["25"]["inputs"]["seed"] == 100 and patched["19_7"]["inputs"]["seed"] == 101
    pos_id, neg_id = orch.find_prompt_nodes(patched)
    assert (pos_id, neg_id) == ("22", "23")
    assert patched["22"]["inputs"]["text"] == "POS" and patched["23"]["inputs"]["text"] == "NEG"
    assert wf["22"]["inputs"]["text"] == ""  # input not mutated


def test_random_seeds_differ_per_sampler():
    _, seeds = orch.patch_workflow(load_wf("chroma.json"), "a", "b")
    assert seeds["25"] != seeds["19_7"]


@pytest.mark.parametrize("model_id,fname", WORKFLOWS.items())
def test_workflows_validate(manifest, model_id, fname):
    assert validate_workflow(load_wf(fname), manifest, model_id) == []


def test_workflow_overrides_apply(manifest):
    for model_id, model in manifest.image_models.items():
        for vkey, variant in model["variants"].items():
            wf = load_wf(model["workflow"])
            for ov in variant["overrides"] + model.get("low_vram_overrides", []):
                assert ov["input"] in wf[ov["node"]]["inputs"], (model_id, vkey, ov)


# -- orchestrator against a fake ComfyUI --------------------------------------------
class FakeComfy(BaseHTTPRequestHandler):
    history: dict = {}
    last_prompt: dict = {}  # body of the most recent POST /prompt, for assertions on what was queued

    def log_message(self, *a):
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(self.history if self.path.startswith("/history/") else {})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/prompt":
            FakeComfy.last_prompt = json.loads(body)
            self._send({"prompt_id": "abc"})
        else:
            self._send({})


@pytest.fixture()
def fake_comfy():
    server = HTTPServer(("127.0.0.1", 0), FakeComfy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_failed_job_is_reported_as_failure(fake_comfy, tmp_path):
    FakeComfy.history = {"abc": {"status": {"status_str": "error", "completed": False, "messages": [
        ["execution_error", {"node_type": "KSampler", "exception_message": "out of memory"}]]}, "outputs": {}}}
    with pytest.raises(orch.PipelineError, match="out of memory"):
        orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", tmp_path, seed=1)


def test_successful_job_returns_glb(fake_comfy, tmp_path):
    FakeComfy.history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {
        "10": {"3d": [{"filename": "m.glb", "subfolder": "3d", "type": "output"}]},
        "28": {"images": [{"filename": "s.png", "subfolder": "", "type": "output"}]},
        "29": {"images": [{"filename": "tmp.png", "subfolder": "", "type": "temp"}]}}}}
    result = orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", tmp_path, seed=5)
    assert result.glb_files == [tmp_path / "3d" / "m.glb"] and result.image_files == [tmp_path / "s.png"]
    assert result.seeds == {"25": 5, "19_7": 6}


def test_success_without_model_file_fails(fake_comfy, tmp_path):
    FakeComfy.history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {}}}
    with pytest.raises(orch.PipelineError, match="3D model"):
        orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", tmp_path)


def test_unreachable_comfy_message(tmp_path):
    with pytest.raises(orch.PipelineError, match="not running"):
        orch.run_pipeline("http://127.0.0.1:9", load_wf("chroma.json"), "p", "n", tmp_path)


# -- live output matching and run grouping -----------------------------------------
def test_classify_matches_the_bundled_workflow_filenames():
    # The exact names SaveImage 28-31, SaveGLB 10 and the merge backend write (verified against
    # chroma.json / zimage.json / sdxl.json / hunyuan3d_head.json), plus head crops.
    assert outputs.classify(Path("ComfyUI_00007_.png")) == "sheet"
    assert outputs.classify(Path("ComfyUI_front_00007_.png")) == "front"
    assert outputs.classify(Path("ComfyUI_left_00007_.png")) == "left"
    assert outputs.classify(Path("ComfyUI_back_00007_.png")) == "back"
    assert outputs.classify(Path("ComfyUI_head_front_00007_.png")) == "head_crop"
    assert outputs.classify(Path("3d") / "ComfyUI_00007_.glb") == "body_glb"
    assert outputs.classify(Path("3d") / "ComfyUI_head_00007_.glb") == "head_glb"
    assert outputs.classify(Path("ComfyUI_merged_python_00007_.glb")) == "merged_glb"
    assert outputs.classify(Path("ComfyUI_merged_00007_.glb")) == "merged_glb"  # no backend tag
    assert outputs.classify(Path("whatever.png")) == "other"


def test_new_files_since_reports_only_files_written_after_the_run_started(tmp_path):
    stale = tmp_path / "ComfyUI_00010_.png"  # leftover of a previous run
    fresh = tmp_path / "ComfyUI_front_00011_.png"
    for path in (stale, fresh):
        path.write_bytes(b"x")
    past = time.time() - 3600
    os.utime(stale, (past, past))
    assert outputs.new_files_since(tmp_path, time.time() - orch.FILE_MTIME_SLACK_SECS) == [fresh]
    assert outputs.new_files_since(tmp_path, past - 10) == [stale, fresh]  # oldest first


def test_run_pipeline_reports_only_this_runs_own_files_midrun(fake_comfy, tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    stale = output_dir / "ComfyUI_00010_.png"
    stale.write_bytes(b"x")
    os.utime(stale, (time.time() - 3600, time.time() - 3600))
    fresh = output_dir / "ComfyUI_front_00011_.png"  # written by the run about to start
    fresh.write_bytes(b"x")
    FakeComfy.history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {
        "10": {"3d": [{"filename": "ComfyUI_00011_.glb", "subfolder": "3d", "type": "output"}]},
        "29": {"images": [{"filename": "ComfyUI_front_00011_.png", "subfolder": "", "type": "output"}]}}}}
    seen: list = []
    result = orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, seed=3,
                               on_files=lambda paths: seen.extend(paths))
    assert fresh in seen and stale not in seen  # the previous run's leftovers are never reported
    assert result.image_files == [output_dir / "ComfyUI_front_00011_.png"]


def test_scan_runs_groups_one_generation_per_counter(tmp_path):
    out = tmp_path / "output"
    (out / "3d").mkdir(parents=True)
    for name in ("ComfyUI_00011_.png", "ComfyUI_front_00011_.png", "ComfyUI_left_00011_.png",
                 "ComfyUI_back_00011_.png"):
        (out / name).write_bytes(b"x")
    (out / "3d" / "ComfyUI_00011_.glb").write_bytes(b"x")
    (out / "ComfyUI_merged_python_00011_.glb").write_bytes(b"x")
    older = out / "ComfyUI_00010_.png"  # a previous run, an hour old
    older.write_bytes(b"x")
    os.utime(older, (time.time() - 3600, time.time() - 3600))

    groups = outputs.scan_runs(out)
    assert len(groups) == 2 and groups[0].counter == 11  # newest run first
    newest = groups[0]
    assert newest.sheet.name == "ComfyUI_00011_.png"
    assert {view: path.name for view, path in newest.cutouts.items()} == {
        "front": "ComfyUI_front_00011_.png", "left": "ComfyUI_left_00011_.png", "back": "ComfyUI_back_00011_.png"}
    assert newest.glb.name == "ComfyUI_merged_python_00011_.glb"  # the merged mesh wins over the body
    assert newest.badges == ["2D", "3D", "Merged"]
    assert groups[1].counter == 10 and groups[1].badges == ["2D"]


def test_scan_runs_keeps_uncountered_files_as_their_own_groups(tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    (out / "renamed_export.png").write_bytes(b"x")  # no ComfyUI counter: never merged into a group
    (out / "ComfyUI_00001_.png").write_bytes(b"x")
    groups = outputs.scan_runs(out)
    assert len(groups) == 2
    by_counter = {group.counter: group for group in groups}
    assert [path.name for path in by_counter[None].files] == ["renamed_export.png"]
    assert by_counter[1].sheet.name == "ComfyUI_00001_.png"


def test_scan_runs_caps_to_the_newest_files(tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    for counter in range(1, 6):
        path = out / f"ComfyUI_{counter:05}_.png"
        path.write_bytes(b"x")
        os.utime(path, (1000.0 + counter, 1000.0 + counter))
    groups = outputs.scan_runs(out, limit=2)
    assert {group.counter for group in groups} == {4, 5}  # only the two newest runs survive the cap


class FakeVramComfy(BaseHTTPRequestHandler):
    """ComfyUI stand-in whose VRAM drops step by step after /free, like a worker unloading models."""
    used_gb: list = []
    freed = False
    reads = 0

    def log_message(self, *a):
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        gib = 1024**3
        if self.path == "/system_stats":
            cls = FakeVramComfy
            used = cls.used_gb[min(cls.reads, len(cls.used_gb) - 1)] if cls.freed else cls.used_gb[0]
            cls.reads += 1 if cls.freed else 0
            self._send({"devices": [{"vram_total": 20 * gib, "vram_free": (20 - used) * gib}]})
        else:
            self._send({})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/free":
            FakeVramComfy.freed = True
        self._send({})


@pytest.fixture()
def fake_vram_comfy(monkeypatch):
    FakeVramComfy.used_gb, FakeVramComfy.freed, FakeVramComfy.reads = [], False, 0
    monkeypatch.setattr(orch.time, "sleep", lambda _s: None)  # no real waiting between polls
    server = HTTPServer(("127.0.0.1", 0), FakeVramComfy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_release_memory_waits_until_the_vram_has_really_dropped(fake_vram_comfy):
    FakeVramComfy.used_gb = [18.0, 18.0, 12.0, 7.0, 6.0, 6.0, 6.0, 6.0, 6.0]
    freed = orch.release_memory(fake_vram_comfy)
    assert FakeVramComfy.freed  # the /free request was sent
    assert freed == pytest.approx(12.0)  # and it waited past the intermediate readings for the settled 6 GB


def test_release_memory_without_readable_vram_does_not_wait(fake_comfy):
    assert orch.release_memory(fake_comfy) is None  # the plain fake has no device stats


def test_vram_stats_reads_used_and_total_from_system_stats(fake_vram_comfy):
    FakeVramComfy.used_gb = [3.5]
    assert orch.vram_stats(fake_vram_comfy) == (pytest.approx(3.5), pytest.approx(20.0))
    assert orch._vram_in_use_gb(fake_vram_comfy) == pytest.approx(3.5)  # the wrapper keeps its contract


def test_vram_stats_degrades_gracefully(monkeypatch):
    gib = 1024**3
    monkeypatch.setattr(orch, "_http_json", lambda url, **kw: {"devices": [{"vram_free": 4 * gib}]})
    assert orch.vram_stats("http://x") == (None, None)  # no vram_total reported: nothing is readable
    monkeypatch.setattr(orch, "_http_json", lambda url, **kw: {"devices": [{"vram_total": 20 * gib, "vram_free": 16 * gib}]})
    assert orch.vram_stats("http://x") == (4.0, 20.0)
    monkeypatch.setattr(orch, "_http_json", lambda url, **kw: {})  # no devices list at all
    assert orch.vram_stats("http://x") is None

    def refused(url, **kw):
        raise OSError("connection refused")

    monkeypatch.setattr(orch, "_http_json", refused)
    assert orch.vram_stats("http://x") is None  # unreachable server: degrades, never throws
    assert orch._vram_in_use_gb("http://x") is None


def test_head_pass_gets_its_own_timeout_headroom(fake_comfy, tmp_path, monkeypatch):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _prepare_two_pass_comfy(output_dir)
    seen: list = []

    def fake_head_pass(base_url, result, output_dir, input_dir, cancel, on_progress, timeout_secs, **kwargs):
        seen.append(timeout_secs)
        result.head_glb_files = [output_dir / "3d" / "head.glb"]

    monkeypatch.setattr(orch, "_run_head_pass", fake_head_pass)
    kwargs = dict(seed=7, pose_params=PoseParams(head_count=6.8), input_dir=tmp_path / "input", run_head_pass=True)
    orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, timeout_secs=1800, **kwargs)
    orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, timeout_secs=1800, head_timeout_secs=90, **kwargs)
    assert seen == [orch.HEAD_PASS_MIN_TIMEOUT_SECS, 90]  # never below the floor by default; an explicit value wins


# -- Phase 3: dual-pass high-octree head runner --------------------------------------------
HEAD_WF = "hunyuan3d_head.json"


def _multi_view_load_images(wf):
    """LoadImage node ids feeding the multi-view conditioning, in front/side/back order."""
    cond = next(n for n in wf.values() if n.get("class_type") == "Hunyuan3Dv2ConditioningMultiView")
    ids = []
    for slot in ("front", "left", "back"):
        encode_id = cond["inputs"][slot][0]
        assert wf[encode_id]["class_type"] == "CLIPVisionEncode"
        load_id = wf[encode_id]["inputs"]["image"][0]
        assert wf[load_id]["class_type"] == "LoadImage"
        ids.append(load_id)
    return ids


def test_head_workflow_is_a_standalone_high_octree_3d_pass(manifest):
    wf = load_wf(HEAD_WF)
    assert validate_head_workflow(wf, manifest) == []
    assert wf["10"]["class_type"] == "SaveGLB"
    assert wf["10"]["inputs"]["filename_prefix"] == "3d/ComfyUI_head"  # distinct from the full-body GLB
    assert wf["19_8"]["inputs"]["octree_resolution"] == 512  # the most VAEDecodeHunyuan3D accepts
    assert load_wf("chroma.json")["19_8"]["inputs"]["octree_resolution"] == 512
    assert len(set(_multi_view_load_images(wf))) == 3  # each view is loaded by its own node


def test_patch_head_workflow_points_load_images_seeds_and_octree():
    wf = load_wf(HEAD_WF)
    heads = [Path("ComfyUI_head_front_00001_.png"), Path("ComfyUI_head_side_00001_.png"), Path("ComfyUI_head_back_00001_.png")]
    patched, seeds = orch.patch_head_workflow(wf, heads, seed=42, octree_resolution=384)
    assert seeds == {"19_7": 42} and patched["19_7"]["inputs"]["seed"] == 42
    images = [patched[nid]["inputs"]["image"] for nid in _multi_view_load_images(patched)]
    assert images == [h.name for h in heads]  # front/side/back order is preserved
    assert patched["19_8"]["inputs"]["octree_resolution"] == 384
    assert wf["41"]["inputs"]["image"] == "" and wf["19_8"]["inputs"]["octree_resolution"] == 512  # input untouched


def _prepare_two_pass_comfy(output_dir: Path) -> None:
    """Fake ComfyUI that reports a finished job with a GLB and a croodable turnaround sheet."""
    FakeComfy.history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {
        "10": {"3d": [{"filename": "m.glb", "subfolder": "3d", "type": "output"}]},
        "28": {"images": [{"filename": "sheet.png", "subfolder": "", "type": "output"}]}}}}
    with Image.new("RGB", (1536, 1024), "white") as im:
        draw = ImageDraw.Draw(im)
        for cx in (256, 768, 1280):
            draw.rectangle([cx - 90, 110, cx + 90, 330], fill=(180, 140, 120))
        im.save(output_dir / "sheet.png")


def test_run_pipeline_head_pass_stages_crops_and_produces_head_glb(fake_comfy, tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _prepare_two_pass_comfy(output_dir)

    result = orch.run_pipeline(
        fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, seed=7,
        pose_params=PoseParams(head_count=6.8), input_dir=tmp_path / "input", run_head_pass=True,
    )
    assert result.head_prompt_id == "abc" and result.head_seeds == {"19_7": 7}
    assert len(result.head_glb_files) == 1 and result.head_glb_files[0].suffix == ".glb"

    queued = FakeComfy.last_prompt["prompt"]  # what pass 2 actually sent to ComfyUI
    assert any(n.get("class_type") == "VAEDecodeHunyuan3D" and n["inputs"]["octree_resolution"] == 512
               for n in queued.values())
    load_images = sorted(n["inputs"]["image"] for n in queued.values() if n.get("class_type") == "LoadImage")
    assert load_images == sorted(p.name for p in result.head_files)
    for crop in result.head_files:
        assert (tmp_path / "input" / crop.name).is_file()  # staged where ComfyUI's LoadImage reads from


def test_run_pipeline_head_pass_octree_override(fake_comfy, tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _prepare_two_pass_comfy(output_dir)

    orch.run_pipeline(
        fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, seed=7,
        pose_params=PoseParams(), input_dir=tmp_path / "input", run_head_pass=True, head_octree_resolution=384,
    )
    queued = FakeComfy.last_prompt["prompt"]
    assert any(n.get("class_type") == "VAEDecodeHunyuan3D" and n["inputs"]["octree_resolution"] == 384
               for n in queued.values())


def test_head_pass_without_pose_params_fails_loudly(fake_comfy, tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _prepare_two_pass_comfy(output_dir)
    with pytest.raises(orch.PipelineError, match="head crops"):
        orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, run_head_pass=True)


# -- Phase 4: dual-backend head/body merge ----------------------------------------------------
def _fake_blender(root: Path, version: str) -> Path:
    exe = root / "Blender Foundation" / f"Blender {version}" / "blender.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("")
    return exe


def test_find_blender_prefers_the_configured_path(tmp_path, monkeypatch):
    exe = tmp_path / "my-blender.exe"
    exe.write_text("")
    monkeypatch.setattr(mhb, "STANDARD_BLENDER_GLOBS", ())
    monkeypatch.setattr(mhb.shutil, "which", lambda name: None)
    assert mhb.find_blender(configured=exe) == exe
    # A configured path that no longer exists falls through to the other sources (all empty here).
    assert mhb.find_blender(configured=tmp_path / "gone.exe") is None


def test_find_blender_scans_standard_install_paths(tmp_path, monkeypatch):
    _fake_blender(tmp_path, "4.0")
    newest = _fake_blender(tmp_path, "5.2")
    monkeypatch.setattr(mhb, "STANDARD_BLENDER_GLOBS",
                        (str(tmp_path / "Blender Foundation" / "Blender *" / "blender.exe"),))
    monkeypatch.setattr(mhb.shutil, "which", lambda name: None)
    assert mhb.find_blender() == newest  # the newest version directory wins


def test_select_backend_force_python_wins_even_with_blender(tmp_path, monkeypatch):
    exe = _fake_blender(tmp_path, "5.2")
    monkeypatch.setattr(mhb, "find_blender", lambda configured=None: exe)
    assert mhb.select_backend(force_python=True) == ("python", None)  # --force-python-merge always wins
    assert mhb.select_backend() == ("blender", exe)


def test_select_backend_falls_back_to_python_without_blender(monkeypatch):
    monkeypatch.setattr(mhb, "find_blender", lambda configured=None: None)
    assert mhb.select_backend() == ("python", None)  # clean fallback, never an error


def test_merged_filename_inherits_the_comfy_counter_and_backend_tag():
    body = Path("ComfyUI_00002_.glb")
    assert mhb.merged_filename(body, "python") == "ComfyUI_merged_python_00002_.glb"
    assert mhb.merged_filename(body, "blender") == "ComfyUI_merged_blender_00002_.glb"
    assert mhb.merged_filename(body) == "ComfyUI_merged_00002_.glb"  # no backend tag requested
    assert mhb.merged_filename(Path("m.glb"), "python") == "m_merged_python.glb"  # no counter -> fallback


def test_resolve_output_defaults_next_to_the_body(tmp_path):
    body = tmp_path / "3d" / "ComfyUI_00002_.glb"
    assert mhb.resolve_output(body, backend_tag="python") == tmp_path / "3d" / "ComfyUI_merged_python_00002_.glb"
    explicit = tmp_path / "elsewhere.glb"
    assert mhb.resolve_output(body, explicit, "blender") == explicit  # an explicit --output always wins


def test_merge_cli_missing_inputs_exit_2(tmp_path, capsys):
    code = mhb.main(["--body", str(tmp_path / "nope.glb"), "--head", str(tmp_path / "also_missing.glb")])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_merge_cli_forwards_flags_to_the_dispatcher(tmp_path, monkeypatch, capsys):
    body = tmp_path / "ComfyUI_00002_.glb"
    head = tmp_path / "ComfyUI_head_00001_.glb"
    body.write_text("x")
    head.write_text("x")
    calls: dict = {}

    def fake_merge(body_path, head_path, output=None, **kwargs):
        calls.update(body=body_path, head=head_path, output=output, **kwargs)
        return mhb.MergeReport("python", tmp_path / "m.glb", 10, 4, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    monkeypatch.setattr(mhb, "merge_body_and_head", fake_merge)
    code = mhb.main(["--body", str(body), "--head", str(head), "--force-python-merge",
                     "--body-cut-height", "0.8", "--head-cut-height", "0.4", "--blend-radius", "0.05"])
    assert code == 0
    assert calls["backend"] == "python"  # --force-python-merge reaches the dispatcher as backend="python"
    assert calls["body_cut_height"] == 0.8 and calls["head_cut_height"] == 0.4
    assert calls["blend_radius"] == 0.05
    summary = json.loads(capsys.readouterr().out)
    assert summary["backend"] == "python" and summary["vertices"] == 10 and summary["faces"] == 4


def test_merge_cli_deprecated_cut_height_alias_maps_to_the_body_cut(tmp_path, monkeypatch):
    body = tmp_path / "b.glb"
    head = tmp_path / "h.glb"
    body.write_text("x")
    head.write_text("x")
    calls: dict = {}

    def fake_merge(body_path, head_path, output=None, **kwargs):
        calls.update(**kwargs)
        return mhb.MergeReport("python", tmp_path / "m.glb", 10, 4, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    monkeypatch.setattr(mhb, "merge_body_and_head", fake_merge)
    assert mhb.main(["--body", str(body), "--head", str(head), "--cut-height", "0.85"]) == 0
    assert calls["body_cut_height"] == 0.85 and calls["head_cut_height"] is None  # the alias only feeds the body cut


def test_merge_cli_missing_python_deps_fails_loudly(tmp_path, monkeypatch, capsys):
    body = tmp_path / "b.glb"
    head = tmp_path / "h.glb"
    body.write_text("x")
    head.write_text("x")

    def no_deps():
        raise mhb.MergeError('Install them with:\n  "python" -m pip install trimesh manifold3d')

    monkeypatch.setattr(mhb, "_import_python_deps", no_deps)
    assert mhb.main(["--body", str(body), "--head", str(head), "--force-python-merge"]) == 1
    assert "pip install trimesh manifold3d" in capsys.readouterr().err


def test_merge_body_and_head_falls_back_when_blender_is_missing(tmp_path, monkeypatch, capsys):
    body = tmp_path / "b.glb"
    head = tmp_path / "h.glb"
    body.write_text("x")
    head.write_text("x")
    monkeypatch.setattr(mhb, "find_blender", lambda configured=None: None)

    def no_deps():
        raise mhb.MergeError("no deps in this test")

    monkeypatch.setattr(mhb, "_import_python_deps", no_deps)
    with pytest.raises(mhb.MergeError):
        mhb.merge_body_and_head(body, head, backend="blender")  # requested Blender is gone -> python fallback
    assert "falling back" in capsys.readouterr().err


def test_run_pipeline_merge_head_records_merged_files_and_backend(fake_comfy, tmp_path, monkeypatch):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _prepare_two_pass_comfy(output_dir)
    calls: list = []

    def fake_merge(body, head, **kwargs):
        calls.append((body, head))
        multipliers.append(kwargs.get("head_scale_multiplier"))
        out = Path(body).parent / f"{Path(body).stem}_merged_python_00001_.glb"
        return mhb.MergeReport("python", out, 8, 6, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    multipliers: list = []
    monkeypatch.setattr(orch, "merge_body_and_head", fake_merge)
    result = orch.run_pipeline(
        fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, seed=7,
        pose_params=PoseParams(head_count=6.8), input_dir=tmp_path / "input",
        run_head_pass=True, merge_head=True, head_scale_multiplier=1.15,
    )
    assert multipliers == [1.15]  # the proportion dial reaches the merge backend
    assert result.glb_files and result.head_glb_files  # the source meshes stay intact
    assert len(result.merged_glb_files) == 1 and result.merge_backend == "python"
    assert calls[0] == (result.glb_files[0], result.head_glb_files[0])
    assert result.merged_glb_files[0].parent == result.glb_files[0].parent  # written next to the body GLB


def test_run_pipeline_merge_head_without_head_pass_fails_loudly(fake_comfy, tmp_path):
    FakeComfy.history = {"abc": {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {
        "10": {"3d": [{"filename": "m.glb", "subfolder": "3d", "type": "output"}]}}}}
    with pytest.raises(orch.PipelineError, match="head pass"):
        orch.run_pipeline(fake_comfy, load_wf("chroma.json"), "p", "n", tmp_path, merge_head=True)


def test_run_pipeline_merge_failure_becomes_a_pipeline_error(fake_comfy, tmp_path, monkeypatch):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _prepare_two_pass_comfy(output_dir)

    def boom(body, head, **kwargs):
        raise mhb.MergeError("blender exploded")

    monkeypatch.setattr(orch, "merge_body_and_head", boom)
    with pytest.raises(orch.PipelineError, match="merge failed"):
        orch.run_pipeline(
            fake_comfy, load_wf("chroma.json"), "p", "n", output_dir, seed=7,
            pose_params=PoseParams(), input_dir=tmp_path / "input", run_head_pass=True, merge_head=True,
        )


def test_detect_neck_cut_fraction_finds_the_pinch():
    """A vertex cloud with a narrow band must be detected as the neck cut plane."""
    rng = np.random.default_rng(0)
    zs = np.linspace(0.0, 1.0, 500)
    radii = np.where(np.abs(zs - 0.6) < 0.05, 0.2, 1.0)  # wide base, narrow neck at z=0.6, wide top
    angles = rng.uniform(0.0, 2.0 * np.pi, zs.shape)
    verts = np.column_stack([radii * np.cos(angles), zs, radii * np.sin(angles)])

    frac, width = mhb.detect_neck_cut_fraction(verts, up=1, window=(0.05, 0.95), fallback=0.5)
    assert 0.55 <= frac <= 0.65  # the detected plane lands inside the pinch band
    assert width < 0.5  # and it is measured narrow (the wide sections are 2.0 across)

    flat = np.array([[0.0, 0.5, 0.0], [1.0, 0.5, 2.0]])  # no extent along the up axis
    frac2, width2 = mhb.detect_neck_cut_fraction(flat, up=1, window=(0.05, 0.95), fallback=0.42)
    assert frac2 == 0.42 and width2 == 0.0  # a degenerate cloud falls back loudly, never silently


def test_head_neck_alignment_seats_the_rings():
    """The translation puts the scaled head ring centroid on the body's, embed below its plane."""
    body_centroid = np.array([0.1, 2.0, -0.2])
    head_centroid = np.array([5.0, -1.0, 3.0])
    t = mhb.head_neck_alignment(body_centroid, 2.0, head_centroid, -1.0, up=1, scale=0.5, embed=0.3)
    assert t[0] == pytest.approx(0.1 - 0.5 * 5.0)   # horizontal axes: scaled head centroid -> body centroid
    assert t[2] == pytest.approx(-0.2 - 0.5 * 3.0)
    assert t[1] == pytest.approx((2.0 - 0.3) - 0.5 * -1.0)  # up axis: head plane embed below body plane
    with pytest.raises(mhb.MergeError):
        mhb.head_neck_alignment(body_centroid, 2.0, head_centroid, -1.0, up=1, scale=0.0, embed=0.3)


def test_head_region_height_and_band_min_width():
    """The scale anchors: height above the cut plane, and the narrower horizontal axis."""
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [-1.0, 3.0, 4.0]])
    assert mhb.head_region_height(verts, up=1, cut_z=1.0) == pytest.approx(2.0)
    assert mhb.head_region_height(verts, up=1, cut_z=3.5) == 0.0  # cut above the top: degenerate

    # A back-hair stretch along Z must not inflate the skull width: the narrower axis (X) wins.
    band = np.array([[0.0, 0.0, 0.0], [0.4, 1.0, 0.0], [0.0, 2.0, 2.0]])
    assert mhb.band_min_width(band, up=1, lo_frac=0.0, hi_frac=1.0) == pytest.approx(0.4)


def test_plan_merge_prefers_head_height_and_falls_back_to_skull_width(monkeypatch):
    """The scale comes from the head-region ratio; degenerate regions fall back to skull widths."""
    rng = np.random.default_rng(1)
    body = rng.uniform(-1, 1, (400, 3)) * [1.0, 5.0, 1.0]   # tall cloud along +Y (top ~5)
    head = rng.uniform(-1, 1, (400, 3)) * [0.5, 1.0, 0.5]   # shorter cloud (top ~1)

    plan = mhb.plan_merge(body, head, up=1)
    assert plan.scale_source == "head_height"
    # The auto-scale anchors on the body's head slot measured at the auto-detected neck pinch,
    # BEFORE BODY_CUT_RAISE_FRACTION lifts the actual cut onto the vertical neck cylinder.
    assert plan.scale_anchor_z <= plan.body_cut_z
    assert plan.scale == pytest.approx(
        mhb.head_region_height(body, 1, plan.scale_anchor_z) / mhb.head_region_height(head, 1, plan.head_cut_z))
    assert plan.neck_scale == pytest.approx(plan.neck_widths[0] / plan.neck_widths[1])
    assert plan.embed == pytest.approx(mhb.DEFAULT_EMBED_FRACTION * (body[:, 1].max() - body[:, 1].min()))
    assert plan.blend_width > plan.embed  # blend_radius only sizes the smoothing band now

    real = mhb.head_region_height

    def degenerate_head(vertices, up, cut_z):
        if float(np.asarray(vertices)[:, up].max()) < 3.0:  # only the short head cloud
            return 0.0
        return real(vertices, up, cut_z)

    monkeypatch.setattr(mhb, "head_region_height", degenerate_head)
    fallback = mhb.plan_merge(body, head, up=1)
    assert fallback.scale_source == "skull_width"
    assert fallback.scale == pytest.approx(
        mhb.band_min_width(body, 1, *mhb.SKULL_BANDS["body"]) /
        mhb.band_min_width(head, 1, *mhb.SKULL_BANDS["head"]))


def test_plan_merge_scale_is_decoupled_from_the_body_cut_height():
    """Neither an explicit higher cut nor the auto cut may change the auto-scale: it anchors on the pinch."""
    rng = np.random.default_rng(3)
    zs = np.linspace(-1.0, 1.0, 6000)
    radii = np.where(np.abs(zs - 0.7) < 0.04, 0.12, 0.45)  # narrow neck pinch at fraction ~0.85
    angles = rng.uniform(0.0, 2.0 * np.pi, zs.shape)
    body = np.column_stack([radii * np.cos(angles), zs, radii * np.sin(angles)])
    head = rng.uniform(-1, 1, (400, 3)) * [0.5, 1.0, 0.5]

    auto = mhb.plan_merge(body, head, up=1)
    assert auto.body_cut_z <= auto.scale_anchor_z + 1e-9  # the auto cut sits on (or below) the pinch
    for offset in (-0.02, 0.02, 0.05):
        explicit = mhb.plan_merge(body, head, up=1, body_cut_height=auto.scale_anchor_fraction + offset)
        assert explicit.scale_anchor_z == pytest.approx(auto.scale_anchor_z)
        assert explicit.auto_scale == pytest.approx(auto.auto_scale)  # the cut height never shrinks the head
        assert explicit.scale == pytest.approx(auto.scale)
    assert explicit.body_cut_z > auto.scale_anchor_z  # the explicit cut really moved


def _ring_cloud(profile, n_levels=400, n_angles=24, span=(0.0, 1.0), centre=(0.0, 0.0)):
    """Vertex cloud of stacked rings: ``profile(z)`` is the ring radius at height z (up axis = y)."""
    zs = np.linspace(span[0], span[1], n_levels)
    angles = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    pts = [(centre[0] + profile(z) * np.cos(a), z, centre[1] + profile(z) * np.sin(a)) for z in zs for a in angles]
    return np.array(pts)


def test_ring_outline_center_ignores_vertex_density():
    """A dense cluster on one side of the ring (bun/jaw) must not drag the centre toward itself."""
    angles = np.linspace(0.0, 2.0 * np.pi, 60, endpoint=False)
    ring = np.column_stack([1.0 + np.cos(angles), 2.0 + np.sin(angles)])
    cluster = np.column_stack([np.full(400, 1.8), np.linspace(1.6, 2.4, 400)])  # inside the ring, one side
    pts = np.vstack([ring, cluster])
    assert np.linalg.norm(pts.mean(axis=0) - [1.0, 2.0]) > 0.15  # the plain mean is skewed
    assert mhb.ring_outline_center(pts) == pytest.approx([1.0, 2.0], abs=0.02)


def test_chin_onset_height_needs_a_cluster_not_a_single_outlier():
    """The chin starts where a share of the slab flares past 1.5x the neck radius; one stray vertex never fires."""
    def profile(z):
        return 0.1 if z < 0.9 else 0.3  # neck cylinder, then a jaw flare from z=0.9

    cloud = _ring_cloud(profile)
    onset = mhb.chin_onset_height(cloud, 1, 0.8, np.zeros(3), 0.1)
    assert onset is not None and 0.89 <= onset <= 0.91

    outlier = np.array([[1.0, 0.82, 0.0]])  # a single vertex far outside the neck, well below the chin
    still = mhb.chin_onset_height(np.vstack([cloud, outlier]), 1, 0.8, np.zeros(3), 0.1)
    assert still == pytest.approx(onset)
    assert mhb.chin_onset_height(_ring_cloud(lambda z: 0.1), 1, 0.8, np.zeros(3), 0.1) is None  # no flare at all


def test_plan_merge_caps_the_auto_cut_below_the_chin():
    """A raised cut would slice the jaw; the auto cut is clamped below the detected chin onset."""
    def profile(z):
        return 0.4 if z < 0.7 else (0.1 if z < 0.86 else 0.3)  # torso, neck, jaw flare from z=0.86

    body = _ring_cloud(profile, n_levels=600, span=(0.0, 1.0))
    head = np.random.default_rng(5).uniform(-1, 1, (400, 3)) * [0.5, 1.0, 0.5]
    plan = mhb.plan_merge(body, head, up=1)
    assert plan.chin_onset_z is not None and 0.85 <= plan.chin_onset_z <= 0.88
    assert plan.body_cut_z < plan.chin_onset_z  # never at or above the chin
    assert plan.body_cut_z <= plan.scale_anchor_z + 1e-9


def test_detect_body_neck_rescans_lower_for_short_figures():
    """A neck below the default window (4-5 head figures) is found by the lower-edge rescan."""
    def profile(z):
        return 0.5 if z < 0.70 else (0.1 if abs(z - 0.74) < 0.02 else 0.3)

    cloud = _ring_cloud(profile, n_levels=800)
    fraction, _width = mhb.detect_body_neck(cloud, 1, 0.87)
    assert 0.71 <= fraction <= 0.77
    tall = _ring_cloud(lambda z: 0.1 if abs(z - 0.9) < 0.02 else 0.4, n_levels=800)  # neck inside the window
    assert mhb.detect_body_neck(tall, 1, 0.87)[0] == pytest.approx(0.9, abs=0.02)


def test_taper_body_neck_matches_the_outline_per_azimuth_and_spares_the_shoulders():
    """The cut ring is drawn in only where the factor says so; vertices below the band or far from the axis stay put."""
    neck = _ring_cloud(lambda z: 0.2, n_levels=300, span=(0.4, 0.8))
    shoulders = _ring_cloud(lambda z: 1.5, n_levels=50, span=(0.5, 0.8))  # far wider than the funnel reaches
    body = np.vstack([neck, shoulders])
    cut_z, height = 0.7, 0.2
    radii = np.full(mhb.RING_OUTLINE_BINS, 0.2)
    factors = np.ones(mhb.RING_OUTLINE_BINS)
    factors[14:34] = 0.5  # the +x half of the ring is drawn in to half its radius

    tapered = mhb.taper_body_neck(body, 1, cut_z, height, np.zeros(3), radii, factors)
    at_cut = np.abs(neck[:, 1] - cut_z) < 1e-3
    front = neck[at_cut & (neck[:, 0] > 0.19) & (np.abs(neck[:, 2]) < 1e-6)]  # azimuth 0 (+x)
    back = neck[at_cut & (neck[:, 0] < -0.19) & (np.abs(neck[:, 2]) < 1e-6)]  # azimuth pi (-x)
    after = tapered[: len(neck)]
    assert np.abs(after[at_cut & (neck[:, 0] > 0.19) & (np.abs(neck[:, 2]) < 1e-6)][:, 0]).max() == pytest.approx(0.1, abs=1e-3)
    assert np.abs(after[at_cut & (neck[:, 0] < -0.19) & (np.abs(neck[:, 2]) < 1e-6)][:, 0]).max() == pytest.approx(0.2, abs=1e-3)
    assert len(front) and len(back)
    below = body[:, 1] < cut_z - height - 1e-9
    assert np.array_equal(tapered[below], body[below])  # nothing under the funnel moves
    assert np.array_equal(tapered[len(neck):], shoulders)  # radially outside the funnel: untouched
    assert mhb.taper_body_neck(body, 1, cut_z, 0.0, np.zeros(3), radii, factors) == pytest.approx(body)


def test_taper_factors_follow_the_head_neck_but_not_a_forward_chin():
    """The body ring is drawn in toward a narrower head neck and out toward a wider one, never past the limits."""
    def body_profile(z):
        return 0.4 if z < 0.7 else (0.2 if z < 0.86 else 0.3)

    body = _ring_cloud(body_profile, n_levels=600, span=(0.0, 1.0))
    head = _ring_cloud(lambda z: 0.1, n_levels=600, span=(0.0, 1.0))
    chin = head[head[:, 1] > 0.55].copy()
    chin[:, 2] += 0.35 * (chin[:, 2] > 0)  # the front half of the upper head juts forward like a jaw
    narrow = mhb.plan_merge(body, np.vstack([head[head[:, 1] <= 0.55], chin]), up=1)
    assert min(narrow.taper_factors) < 0.8  # the narrower head neck draws the ring in
    wide_head = _ring_cloud(lambda z: 0.3, n_levels=600, span=(0.0, 1.0))
    wide = mhb.plan_merge(body, wide_head, up=1)
    assert min(wide.taper_factors) > min(narrow.taper_factors)  # a wider head neck leaves the body ring bigger
    assert max(wide.taper_factors) > max(narrow.taper_factors)
    for plan in (narrow, wide):
        low, high = mhb.TAPER_SCALE_LIMITS
        assert low - 1e-9 <= min(plan.taper_factors) and max(plan.taper_factors) <= high + 1e-9


def test_ring_radial_profile_fills_sparse_bins():
    angles = np.linspace(0.0, 2.0 * np.pi, 9, endpoint=False)  # far fewer points than bins
    ring = 0.3 * np.column_stack([np.cos(angles), np.sin(angles)])
    profile = mhb.ring_radial_profile(ring, np.zeros(2))
    assert profile is not None and len(profile) == mhb.RING_OUTLINE_BINS and (profile > 0.25).all()
    assert mhb.ring_radial_profile(ring[:2], np.zeros(2)) is None  # too few points for a closed profile


def test_smooth_seam_band_never_moves_a_vertex_past_the_bound():
    trimesh = pytest.importorskip("trimesh")
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    spiked = mesh.vertices.copy()
    spiked[0] *= 3.0  # a spike the Laplacian would otherwise drag far
    mesh.vertices = spiked
    before = mesh.vertices.copy()
    band = 0.6
    mhb._smooth_seam_band(mesh, 1, 0.0, band)
    moved = np.linalg.norm(mesh.vertices - before, axis=1)
    assert moved.max() <= mhb.SMOOTH_MAX_DISPLACEMENT * band + 1e-9
    assert moved.max() > 0.0  # the band was actually smoothed


def test_largest_component_face_mask_drops_stray_fragments():
    """Stray shells are masked out; fragments attached at a single vertex stay with the main shell."""
    faces = np.array([
        [0, 1, 2],   # main component
        [0, 2, 3],   # main component
        [4, 5, 6],   # stray disconnected shell
        [3, 7, 8],   # fragment touching the main component at vertex 3 (vertex connectivity)
    ])
    mask = mhb.largest_component_face_mask(faces)
    assert mask.tolist() == [True, True, False, True]
    assert mhb.largest_component_face_mask(np.zeros((0, 3), dtype=np.int64)).shape == (0,)


def test_merge_python_end_to_end_on_synthetic_meshes(tmp_path, monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("manifold3d")
    # A uniform box has no neck pinch to detect; pin the scale anchor onto the explicit cut plane.
    monkeypatch.setattr(mhb, "detect_body_neck", lambda vertices, up, fallback: (0.87, 1.0))
    body = trimesh.creation.box(extents=[1, 7, 1])  # a standing figure along +Y (glTF meshes are Y-up)
    head = trimesh.creation.box(extents=[0.6, 1.2, 0.6])
    head.apply_translation([3, 3, 0])  # starts far away; alignment must seat it on the neck
    body_path = tmp_path / "ComfyUI_00002_.glb"
    head_path = tmp_path / "ComfyUI_head_00001_.glb"
    body.export(str(body_path))
    head.export(str(head_path))

    # Explicit cut planes make the outcome deterministic: the body keeps y <= 2.59 (its head slot
    # above the cut is 3.5 - 2.59 = 0.91 tall), the head is cut at its own plane y = 2.46 (its head
    # region above the cut is 3.6 - 2.46 = 1.14 tall) and scaled by the head-region height ratio
    # 0.91/1.14 so it fills exactly that slot. The neck ring is embedded only DEFAULT_EMBED_FRACTION
    # (0.005 * 7 = 0.035) below the body's cut plane -- just enough for a watertight union.
    report = mhb.merge_python(body_path, head_path, tmp_path / "merged.glb",
                              body_cut_height=0.87, head_cut_height=0.05, blend_radius=0.03)
    assert report.backend == "python" and report.vertices > 0 and report.faces > 0
    assert report.repair_path == "direct"  # clean boxes need no repair rung
    assert report.body_cut_fraction == pytest.approx(0.87) and report.head_cut_fraction == pytest.approx(0.05)
    assert report.scale_factor == pytest.approx(0.91 / 1.14)  # scaled by the head-region height ratio
    assert report.scale_source == "head_height"
    assert report.neck_scale == pytest.approx(1.0 / 0.6)      # the old neck-ring-ratio diagnostic
    assert report.neck_widths == pytest.approx((1.0, 0.6))
    assert report.head_region_heights == pytest.approx((0.91, 1.14))
    assert report.skull_widths == pytest.approx((1.0, 0.6))

    merged = trimesh.load(str(tmp_path / "merged.glb"), force="mesh")
    assert merged.is_watertight  # the capped cuts plus the manifold union stayed sealed
    lo, hi = merged.bounds
    assert abs(lo[1] + 3.5) < 2e-3  # the body's feet are untouched
    assert abs(hi[1] - 3.465) < 2e-3  # the scaled head fills the body's slot: (2.59 - 0.035) + 0.91
    assert max(abs(lo[0]), abs(hi[0]), abs(lo[2]), abs(hi[2])) <= 0.5 + 1e-4  # the scaled head stays inside

    # The dispatcher names the output dynamically and tags it with the backend that ran.
    report2 = mhb.merge_body_and_head(body_path, head_path, backend="python")
    assert report2.output == tmp_path / "ComfyUI_merged_python_00002_.glb" and report2.output.is_file()


# -- the pure-Python repair ladder (direct -> trimesh_repair -> pymeshfix -> voxel_remesh) -----
class _FakeBoolean:
    """Stands in for trimesh.boolean: fails with the queued exceptions, then returns the sentinel."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def union(self, meshes, engine=None, **kwargs):
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _fake_trimesh(outcomes) -> "object":
    import types

    return types.SimpleNamespace(boolean=_FakeBoolean(outcomes))


def test_union_ladder_escalates_to_trimesh_repair(tmp_path, capsys):
    trimesh = pytest.importorskip("trimesh")
    parts = [trimesh.creation.box(extents=[1, 1, 1]), trimesh.creation.box(extents=[0.5, 0.5, 0.5])]
    sentinel = object()
    fake = _fake_trimesh([ValueError("Not all meshes are volumes!"), sentinel])
    mesh, path = mhb._union_with_repairs(fake, parts)
    assert mesh is sentinel and path == "trimesh_repair"
    assert "direct union failed" in capsys.readouterr().err


def test_union_ladder_skips_pymeshfix_when_not_installed_and_uses_voxel_remesh(tmp_path, monkeypatch, capsys):
    trimesh = pytest.importorskip("trimesh")
    parts = [trimesh.creation.box(extents=[1, 1, 1]), trimesh.creation.box(extents=[0.5, 0.5, 0.5])]
    sentinel = object()
    fake = _fake_trimesh([ValueError("boom"), ValueError("still boom"), sentinel])
    monkeypatch.setattr(mhb, "_repair_pymeshfix", lambda mesh: (_ for _ in ()).throw(ImportError("no pymeshfix")))
    monkeypatch.setattr(mhb, "_repair_voxel", lambda mesh: mesh)
    mesh, path = mhb._union_with_repairs(fake, parts)
    assert mesh is sentinel and path == "voxel_remesh"
    err = capsys.readouterr().err
    assert "pymeshfix is not installed; skipping that rung" in err  # logged, never silently skipped


def test_union_ladder_fails_loudly_with_the_install_command(tmp_path, monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    parts = [trimesh.creation.box(extents=[1, 1, 1]), trimesh.creation.box(extents=[0.5, 0.5, 0.5])]
    fake = _fake_trimesh([ValueError("boom")])  # every attempt fails
    monkeypatch.setattr(mhb, "_repair_pymeshfix", lambda mesh: (_ for _ in ()).throw(ImportError("no pymeshfix")))
    monkeypatch.setattr(mhb, "_repair_voxel", lambda mesh: (_ for _ in ()).throw(ImportError("no skimage")))
    with pytest.raises(mhb.MergeError, match="pip install pymeshfix scikit-image"):
        mhb._union_with_repairs(fake, parts)


def test_pymeshfix_and_voxel_rungs_produce_volumes():
    trimesh = pytest.importorskip("trimesh")
    pymeshfix = pytest.importorskip("pymeshfix")
    # A box with a duplicated-face seam (non-manifold edge) -- exactly what Hunyuan3D leaves behind.
    box = trimesh.creation.box(extents=[1, 1, 1])
    doubled = trimesh.Trimesh(vertices=box.vertices, faces=np.concatenate([box.faces, box.faces[:6]]), process=False)
    assert not doubled.is_volume

    fixed = mhb._repair_pymeshfix(doubled)
    assert fixed.is_volume and len(fixed.faces) == len(box.faces)  # pymeshfix keeps the shape, drops the seam

    remeshed = mhb._repair_voxel(box)
    assert remeshed.is_volume and abs(remeshed.volume - 1.0) < 0.05  # voxel remesh preserves the volume


def test_config_blender_path_roundtrips_and_defaults_to_none(tmp_path):
    cfg = make_cfg(tmp_path)
    assert cfg.blender_path is None  # older installs have no blender setting; auto-detection applies
    cfg.blender_path = str(tmp_path / "blender.exe")
    cfg.save()
    assert InstallConfig.load(tmp_path).blender_path == cfg.blender_path


# -- config, uninstall safety, updates ---------------------------------------------------
def make_cfg(root: Path, llm: bool = True) -> InstallConfig:
    return InstallConfig(
        install_dir=str(root), app_version="1.0.0", image_model="chroma", variant="uncanny", content="standard",
        prompt_style="t5", gpu=GpuChoice("amd:0", "AMD Radeon RX 7900 XT", "amd", 2, "gfx1100"),
        llm=LlmConfig("small", "Qwen3 4B", "llm/models/q.gguf", "gpu", "AMD", 0) if llm else None,
        manifest_snapshot={"comfyui_commit": "a" * 40, "files": {"uncanny": "x"}, "llama_cpp_tag": "b1"},
    )


def test_config_roundtrip(tmp_path):
    make_cfg(tmp_path).save()
    cfg = InstallConfig.load(tmp_path)
    assert cfg.gpu.device_index == 2 and cfg.llm.size == "small" and cfg.comfy_url.endswith(":8188")


def test_launchers_use_gpu_env(tmp_path):
    cfg = make_cfg(tmp_path)
    files = si.write_launchers(cfg)
    text = (tmp_path / "Start ComfyUI.bat").read_text()
    assert 'set "HIP_VISIBLE_DEVICES=2"' in text and "main.py" in text
    assert any("Language Model" in f.name for f in files)
    assert "GGML_VK_VISIBLE_DEVICES=0" in (tmp_path / "Start Language Model.bat").read_text()


def test_uninstall_refuses_foreign_folder(tmp_path):
    (tmp_path / "important.txt").write_text("x")
    with pytest.raises(si.UnsafeUninstall):
        si.check_safe_to_delete(tmp_path)
    with pytest.raises(si.UnsafeUninstall):
        si.check_safe_to_delete(Path(tmp_path.anchor))


def test_uninstall_keeps_models(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "remove_shortcuts", lambda: None)
    monkeypatch.setattr(si, "unregister_uninstall", lambda: None)
    root = tmp_path / "install"
    make_cfg(root).save()
    (root / "ComfyUI" / "models" / "vae").mkdir(parents=True)
    (root / "ComfyUI" / "models" / "vae" / "ae.safetensors").write_text("m")
    (root / "ComfyUI" / "main.py").write_text("code")
    (root / "env").mkdir()
    si.uninstall(root, keep_models=True)
    assert (root / "ComfyUI" / "models" / "vae" / "ae.safetensors").exists()
    assert not (root / "ComfyUI" / "main.py").exists() and not (root / "env").exists() and not (root / CONFIG_NAME).exists()


def test_uninstall_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "remove_shortcuts", lambda: None)
    monkeypatch.setattr(si, "unregister_uninstall", lambda: None)
    root = tmp_path / "install"
    make_cfg(root).save()
    (root / "ComfyUI" / "models").mkdir(parents=True)
    si.uninstall(root)
    assert not root.exists()


def test_update_diff(tmp_path):
    cfg = make_cfg(tmp_path)
    remote = {"app": {"version": "1.1.0"}, "comfyui": {"commit": "b" * 40}, "llama_cpp": {"tag": "b2"},
              "files": {"uncanny": {"sha256": "y", "dest": "ComfyUI/models/diffusion_models/u.safetensors"}}}
    report = diff_manifests(cfg, remote)
    assert report.available and len(report.changes) == 4
    same = {"app": {"version": "1.0.0"}, "comfyui": {"commit": "a" * 40}, "llama_cpp": {"tag": "b1"}, "files": {"uncanny": {"sha256": "x", "dest": "a/b"}}}
    assert not diff_manifests(cfg, same).available

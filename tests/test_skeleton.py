import json

import pytest
from PIL import Image, ImageChops

from pipeline_installer.runtime import skeleton as skm
from pipeline_installer.runtime.prompts import PoseParams
from pipeline_installer.runtime.skeleton import (
    HEAD_TOP, JOINTS, MIRROR, SAFE_MAX, SAFE_MIN, Skeleton, SkeletonError, VIEW_JOINTS, build_meta, render_png,
    write_wireframe,
)

PARAM_SETS = [
    PoseParams(height_scale=1.0, head_count=7.5),
    PoseParams(height_scale=0.8, head_count=5.5, shoulder_width=0.9, hip_width=1.2, stance_width=0.8, elbow_flare=0.3),
    PoseParams(height_scale=1.04, head_count=8.5, shoulder_width=1.3),
]


@pytest.fixture(scope="module")
def gen():
    return skm.load_generator()


def assert_same_points(a, b):
    assert a.keys() == b.keys()
    for name in a:
        assert a[name] == pytest.approx(b[name], abs=1e-12), name


def test_joint_list_matches_the_generator(gen):
    assert JOINTS == tuple(gen.JOINT_NAMES)
    assert set(VIEW_JOINTS["side"]) == {n for n in JOINTS if not n.startswith("r_")} | {HEAD_TOP}
    assert not {"nose", "l_eye", "r_eye"} & set(VIEW_JOINTS["back"])


@pytest.mark.parametrize("params", PARAM_SETS)
def test_baseline_is_normalised_symmetric_and_inside_the_safe_margin(params):
    sk = Skeleton.from_params(params)
    for p in sk.points.values():
        assert all(SAFE_MIN <= v <= SAFE_MAX for v in p)
    for name, partner in MIRROR.items():
        assert sk.points[name][0] + sk.points[partner][0] == pytest.approx(1.0)
        assert sk.points[name][1] == sk.points[partner][1] and sk.points[name][2] == sk.points[partner][2]
    assert sk.points["nose"][0] == 0.5 and sk.points["neck"][0] == 0.5


@pytest.mark.parametrize("params", PARAM_SETS)
def test_unedited_skeleton_renders_exactly_like_the_generator(gen, params):
    image, _anchors, _skeletons = gen.render_strip(gen.PoseConfig(**params.to_dict()))
    ours = render_png(Skeleton.from_params(params), (1536, 1024))
    assert ours.size == (1536, 1024) and ours.mode == "RGB"
    assert ImageChops.difference(image, ours).getbbox() is None  # same palette, limb list, widths and ground line


@pytest.mark.parametrize("params", PARAM_SETS)
def test_unedited_meta_matches_the_generator(gen, params):
    cfg = gen.PoseConfig(**params.to_dict())
    _image, anchors, skeletons = gen.render_strip(cfg)
    expected = gen.build_meta(cfg, anchors, skeletons)
    got = build_meta(Skeleton.from_params(params))
    assert got["canvas"] == expected["canvas"] and got["view_order"] == expected["view_order"]
    for a, b in zip(got["panels"], expected["panels"]):
        assert a["head_neck_collarbone_crop"]["bbox"] == pytest.approx(b["head_neck_collarbone_crop"]["bbox"], abs=0.2)
        assert set(a["joints"]) == set(b["joints"])
        for name, point in b["joints"].items():
            assert (a["joints"][name] is None) == (point is None)


# -- editing constraints -------------------------------------------------------------------------
def test_front_drag_locks_height_across_views_and_mirrors_x():
    sk = Skeleton.from_params(PoseParams())
    sk.move("l_wrist", "front", 0.80, 0.45)
    assert sk.view_points("front")["l_wrist"] == pytest.approx((0.80, 0.45))
    assert sk.view_points("front")["r_wrist"] == pytest.approx((0.20, 0.45))
    assert sk.view_points("back")["l_wrist"] == pytest.approx((0.20, 0.45))
    assert sk.view_points("back")["r_wrist"] == pytest.approx((0.80, 0.45))
    assert sk.view_points("side")["l_wrist"][1] == pytest.approx(0.45)


def test_back_drag_is_the_mirror_of_a_front_drag():
    a, b = Skeleton.from_params(PoseParams()), Skeleton.from_params(PoseParams())
    a.move("l_knee", "front", 0.7, 0.8)
    b.move("l_knee", "back", 0.3, 0.8)
    assert_same_points(a.points, b.points)


def test_without_symmetry_only_the_dragged_joint_moves():
    sk = Skeleton.from_params(PoseParams())
    right = list(sk.points["r_elbow"])
    sk.move("l_elbow", "front", 0.9, 0.4, symmetry=False)
    assert sk.points["r_elbow"] == right and sk.points["l_elbow"][:2] == pytest.approx([0.9, 0.4])


def test_centre_joints_stay_on_the_centerline_only_while_symmetry_is_on():
    sk = Skeleton.from_params(PoseParams())
    sk.move("neck", "front", 0.7, 0.2, symmetry=True)
    assert sk.points["neck"][0] == 0.5 and sk.points["neck"][1] == pytest.approx(0.2)
    sk.move("neck", "front", 0.7, 0.2, symmetry=False)
    assert sk.points["neck"][0] == pytest.approx(0.7)


def test_side_drag_edits_depth_only():
    sk = Skeleton.from_params(PoseParams())
    front, back = dict(sk.view_points("front")), dict(sk.view_points("back"))
    sk.move("l_hip", "side", 0.62, sk.points["l_hip"][1])
    assert sk.points["l_hip"][2] == pytest.approx(0.62) and sk.points["r_hip"][2] == pytest.approx(0.62)
    assert sk.view_points("front") == front and sk.view_points("back") == back


def test_drags_are_clamped_to_the_safe_margin():
    sk = Skeleton.from_params(PoseParams())
    sk.move("l_wrist", "front", 5.0, -3.0)
    assert sk.points["l_wrist"][0] == SAFE_MAX and sk.points["r_wrist"][0] == pytest.approx(1 - SAFE_MAX)
    assert sk.points["l_wrist"][1] == SAFE_MIN
    sk.move("l_ankle", "side", -1.0, 9.0)
    assert sk.points["l_ankle"][2] == SAFE_MIN and sk.points["l_ankle"][1] == SAFE_MAX


def test_head_top_only_moves_vertically():
    sk = Skeleton.from_params(PoseParams())
    before = list(sk.points[HEAD_TOP])
    sk.move(HEAD_TOP, "front", 0.9, 0.1)
    assert sk.points[HEAD_TOP] == [before[0], pytest.approx(0.1), before[2]]


def test_joints_a_panel_does_not_show_cannot_be_dragged_there():
    sk = Skeleton.from_params(PoseParams())
    with pytest.raises(SkeletonError):
        sk.move("r_knee", "side", 0.5, 0.5)
    with pytest.raises(SkeletonError):
        sk.move("nose", "back", 0.5, 0.5)
    with pytest.raises(SkeletonError):
        sk.move("nose", "top", 0.5, 0.5)


# -- proportions and presets ---------------------------------------------------------------------
def test_retarget_keeps_manual_offsets_and_returns_home():
    sk = Skeleton.from_params(PoseParams(height_scale=1.0, head_count=7.5))
    sk.move("l_wrist", "front", 0.78, 0.5)
    edited = list(sk.points["l_wrist"])
    base_old = Skeleton.from_params(PoseParams(height_scale=1.0, head_count=7.5)).points
    new = PoseParams(height_scale=0.85, head_count=6.0)
    sk.retarget(new)
    base_new = Skeleton.from_params(new).points
    for i in range(3):
        assert sk.points["l_wrist"][i] - base_new["l_wrist"][i] == pytest.approx(edited[i] - base_old["l_wrist"][i])
    assert sk.points["l_ankle"] == pytest.approx(base_new["l_ankle"])
    assert sk.params == new
    sk.reset()
    assert_same_points(sk.points, base_new)


def test_retarget_with_the_same_parameters_changes_nothing():
    sk = Skeleton.from_params(PoseParams())
    sk.move("nose", "front", 0.5, 0.1)
    before = sk.copy()
    sk.retarget(PoseParams())
    assert sk == before


def test_a_pose_is_the_unmodified_baseline_and_t_pose_puts_the_arms_out_flat():
    params = PoseParams()
    a = Skeleton.from_params(params, "a_pose")
    t = Skeleton.from_params(params, "t_pose")
    for side, sign in (("l", 1), ("r", -1)):
        sh, el, wr = (t.points[f"{side}_{n}"] for n in ("shoulder", "elbow", "wrist"))
        assert el[1] == wr[1] == sh[1]
        assert sign * (el[0] - sh[0]) > 0 and sign * (wr[0] - el[0]) > 0 and SAFE_MIN <= wr[0] <= SAFE_MAX
        assert el[2] == wr[2] == sh[2]
    assert a.points["l_wrist"][1] > t.points["l_wrist"][1]  # in the A-pose the hands hang lower
    assert t.points["l_wrist"][0] > a.points["l_wrist"][0]


def test_heroic_widens_the_stance_and_pushes_the_chest_out():
    plain, heroic = Skeleton.from_params(PoseParams()), Skeleton.from_params(PoseParams(), "heroic")
    assert heroic.points["l_shoulder"][0] > plain.points["l_shoulder"][0]
    assert heroic.points["l_shoulder"][2] < plain.points["l_shoulder"][2]  # forward is toward 0 in the side view
    assert heroic.params == plain.params


def test_unknown_preset_is_rejected():
    with pytest.raises(SkeletonError):
        Skeleton.from_params(PoseParams(), "yoga")


# -- Kibbe types ---------------------------------------------------------------------------------
def kibbe_skeleton(key, preset="a_pose"):
    return Skeleton.from_params(skm.frame_params(key, PoseParams()), preset, key)


def test_all_thirteen_kibbe_types_in_their_five_families():
    families = {}
    for key, kibbe in skm.KIBBE.items():
        families.setdefault(kibbe.family, []).append(key)
    assert families == {"Dramatic": ["D", "SD"], "Natural": ["N", "FN", "SN"], "Classic": ["C", "DC", "SC"],
                        "Gamine": ["G", "FG", "SG"], "Romantic": ["TR", "R"]}


@pytest.mark.parametrize("key", list(skm.KIBBE))
def test_kibbe_types_fit_the_sliders_and_the_canvas(key):
    p = skm.frame_params(key, PoseParams())
    for name, (lo, hi) in PoseParams.RANGES.items():
        assert lo <= getattr(p, name) <= hi, name
    assert 0.75 <= p.height_scale <= 1.05 and round(p.height_scale, 2) == p.height_scale  # the height slider's range and step
    assert (p.head_count * 2) % 1 == 0  # the head count slider moves in half heads
    for point in kibbe_skeleton(key).points.values():
        assert all(SAFE_MIN < v < SAFE_MAX for v in point)


def test_kibbe_types_are_all_different_and_neutral_is_the_plain_baseline():
    seen = [tuple(round(v, 4) for p in kibbe_skeleton(k).points.values() for v in p) for k in skm.KIBBE]
    assert len(set(seen)) == 13
    neutral = Skeleton.from_params(skm.frame_params("", PoseParams(height_scale=0.9, head_count=6.5)))
    assert neutral.frame == "" and neutral.params == PoseParams(height_scale=0.9, head_count=6.5)


def test_kibbe_types_read_as_their_descriptions():
    m = {k: skm.measurements(kibbe_skeleton(k)) for k in skm.KIBBE}
    sk = {k: kibbe_skeleton(k).points for k in skm.KIBBE}

    def slope(k):  # how far the shoulder sits below the neck
        return sk[k]["l_shoulder"][1] - sk[k]["neck"][1]

    assert m["FN"]["shoulders"] > m["N"]["shoulders"] > m["C"]["shoulders"] > m["D"]["shoulders"]  # broad, blunt vs narrow, sharp
    assert m["R"]["shoulders"] < m["C"]["shoulders"] and m["TR"]["shoulders"] < m["C"]["shoulders"]
    assert slope("FN") < slope("DC") < slope("C") < slope("SC") < slope("R")  # square and crisp ... sloped
    assert m["D"]["height"] > m["C"]["height"] > m["SG"]["height"] and m["FN"]["height"] > m["SN"]["height"] > m["G"]["height"]
    assert m["FG"]["legs"] > m["G"]["legs"] and m["D"]["legs"] > m["C"]["legs"]  # long-looking limbs
    assert m["FN"]["arms"] > m["SN"]["arms"] and m["D"]["arms"] > m["R"]["arms"]
    assert m["R"]["shoulder_hip_ratio"] < m["C"]["shoulder_hip_ratio"] < m["FN"]["shoulder_hip_ratio"]  # width sits in the shoulders for Natural, least for Romantic


def test_t_pose_and_heroic_work_on_top_of_a_kibbe_type():
    t = kibbe_skeleton("FN", "t_pose").points
    assert t["l_wrist"][1] == t["l_elbow"][1] == t["l_shoulder"][1]
    assert kibbe_skeleton("FN", "heroic").points != kibbe_skeleton("FN").points


def test_the_kibbe_type_is_saved_copied_and_validated():
    sk = kibbe_skeleton("SD")
    assert sk.copy().frame == "SD" and Skeleton.from_dict(json.loads(json.dumps(sk.to_dict()))).frame == "SD"
    data = sk.to_dict()
    data["settings"]["frame"] = "XYZ"
    with pytest.raises(SkeletonError):
        Skeleton.from_dict(data)
    with pytest.raises(SkeletonError):
        Skeleton.from_params(PoseParams(), frame="XYZ")
    legacy = Skeleton.from_params(PoseParams()).to_dict()
    legacy["settings"].pop("frame")  # files saved before Kibbe types existed still load
    assert Skeleton.from_dict(legacy).frame == ""


def test_changing_the_kibbe_type_keeps_manual_edits_as_offsets():
    sk = Skeleton.from_params(PoseParams())
    sk.move("l_wrist", "front", 0.78, 0.5)
    edited, old = list(sk.points["l_wrist"]), Skeleton.from_params(PoseParams()).points["l_wrist"]
    params = skm.frame_params("FN", sk.params)
    sk.retarget(params, frame="FN")
    new = Skeleton.from_params(params, frame="FN").points["l_wrist"]
    assert sk.frame == "FN" and sk.params == params
    for i in range(3):
        assert sk.points["l_wrist"][i] - new[i] == pytest.approx(edited[i] - old[i])


def test_measurements_describe_the_current_shape():
    sk = Skeleton.from_params(PoseParams(height_scale=1.0, head_count=7.5))
    m = skm.measurements(sk)
    assert m["height"] == pytest.approx(0.9, abs=0.01)  # a height scale of 1.0 fills 90% of the frame
    assert 0.12 < m["shoulders"] < 0.22 and 0.08 < m["hips"] < 0.16 and m["shoulder_hip_ratio"] > 1
    assert 0.45 < m["legs"] < 0.55 and 0.3 < m["arms"] < 0.5
    sk.move("l_shoulder", "front", 0.95, sk.points["l_shoulder"][1])
    assert skm.measurements(sk)["shoulders"] > m["shoulders"]  # it follows an edit
    sk.move(skm.HEAD_TOP, "front", 0.5, sk.points[skm.HEAD_TOP][1] + 0.1)
    assert skm.measurements(sk)["height"] < m["height"]


# -- JSON ----------------------------------------------------------------------------------------
def test_skeleton_json_round_trip():
    sk = Skeleton.from_params(PoseParams(head_count=6.5, shoulder_width=1.1), "heroic")
    sk.move("l_wrist", "front", 0.77, 0.5)
    again = Skeleton.from_dict(json.loads(json.dumps(sk.to_dict())))
    assert again.preset == "heroic" and again.params == sk.params and again.ground == pytest.approx(sk.ground)
    for name in sk.points:
        assert again.points[name] == pytest.approx(sk.points[name], abs=1e-6)


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("keypoints"),
    lambda d: d["keypoints"].pop("nose"),
    lambda d: d["keypoints"]["nose"].update(x="far"),
    lambda d: d["keypoints"]["nose"].update(y=float("nan")),
    lambda d: d["keypoints"]["nose"].pop("z"),
    lambda d: d["settings"].update(preset="yoga"),
    lambda d: d["settings"].update(head_count="tall"),
])
def test_bad_skeleton_files_fail_loudly(mutate):
    data = Skeleton.from_params(PoseParams()).to_dict()
    mutate(data)
    with pytest.raises(SkeletonError):
        Skeleton.from_dict(data)
    with pytest.raises(SkeletonError):
        Skeleton.from_dict("nope")


def test_out_of_range_values_in_a_file_are_clamped():
    data = Skeleton.from_params(PoseParams()).to_dict()
    data["keypoints"]["l_wrist"].update(x=7, y=-2)
    sk = Skeleton.from_dict(data)
    assert sk.points["l_wrist"][:2] == [SAFE_MAX, SAFE_MIN]


# -- PNG export ----------------------------------------------------------------------------------
@pytest.mark.parametrize("size", [(1536, 1024), (1152, 768)])
def test_png_has_the_requested_size_black_background_and_openpose_colours(gen, size):
    sk = Skeleton.from_params(PoseParams())
    image = render_png(sk, size)
    assert image.size == size and image.mode == "RGB"
    assert image.getpixel((0, 0)) == (0, 0, 0) and image.getpixel((size[0] - 1, 0)) == (0, 0, 0)
    w, h = size
    pts = sk.view_points("front")  # the side view's limbs overlap, so only the front view has unambiguous midpoints
    for ja, jb, key in (("l_shoulder", "l_elbow", "l_upper_arm"), ("l_hip", "l_knee", "l_thigh"), ("r_knee", "r_ankle", "r_calf")):
        mx = (pts[ja][0] + pts[jb][0]) / 2 * w / 3
        my = (pts[ja][1] + pts[jb][1]) / 2 * h
        assert image.getpixel((round(mx), round(my))) == gen.COLORS[key]


def test_line_width_scales_with_the_canvas(gen):
    sk = Skeleton.from_params(PoseParams())

    def run_length(size):
        image = render_png(sk, size)
        w, h = size
        nose_y, neck_y = sk.points["nose"][1], sk.points["neck"][1]
        y = round((nose_y + neck_y) / 2 * h)  # the vertical neck-to-nose limb in the front view
        x = round(0.5 * w / 3)
        count, i = 0, x
        while image.getpixel((i - 1, y)) == gen.COLORS["neck_nose"]:
            i -= 1
        while image.getpixel((i, y)) == gen.COLORS["neck_nose"]:
            count, i = count + 1, i + 1
        return count

    assert run_length((1536, 1024)) == gen.PoseConfig().line_width
    assert run_length((1152, 768)) == round(gen.PoseConfig().line_width * 0.75)


def test_edits_show_up_in_the_png():
    sk = Skeleton.from_params(PoseParams())
    before = render_png(sk)
    sk.move("l_wrist", "front", 0.9, 0.6)
    assert ImageChops.difference(before, render_png(sk)).getbbox() is not None


def test_write_wireframe_uses_the_orchestrator_names_and_a_meta_in_1536_space(tmp_path):
    for size in ((1536, 1024), (1152, 768)):
        strip, meta = write_wireframe(Skeleton.from_params(PoseParams()), size, tmp_path / "input")
        assert strip.name == f"3view_wireframe_{size[0]}x{size[1]}.png" and meta.name == "wireframe_meta.json"
        with Image.open(strip) as im:
            assert im.size == size
        data = json.loads(meta.read_text(encoding="utf-8"))
        assert data["canvas"] == {"width": 1536, "height": 1024}  # the crops rescale to whatever sheet size is generated
        assert [p["view"] for p in data["panels"]] == ["front", "side", "back"]


def test_edited_head_top_moves_the_head_crop():
    sk = Skeleton.from_params(PoseParams())
    top_before = build_meta(sk)["panels"][0]["head_neck_collarbone_crop"]["bbox"][1]
    sk.move(HEAD_TOP, "front", 0.5, sk.points[HEAD_TOP][1] + 0.05)
    assert build_meta(sk)["panels"][0]["head_neck_collarbone_crop"]["bbox"][1] > top_before


def test_no_gpu_libraries_are_loaded_by_editing_and_export(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys\n"
        "from pipeline_installer.runtime.prompts import PoseParams\n"
        "from pipeline_installer.runtime.skeleton import Skeleton, write_wireframe\n"
        "sk = Skeleton.from_params(PoseParams())\n"
        "sk.move('l_wrist', 'front', 0.8, 0.5)\n"
        "sk.retarget(PoseParams(head_count=6.5))\n"
        f"write_wireframe(sk, (1536, 1024), __import__('pathlib').Path(r'{tmp_path}'))\n"
        "bad = [m for m in ('torch', 'tensorflow', 'onnxruntime', 'cupy') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    src = Path(skm.__file__).resolve().parents[2]
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(src)})
    assert proc.returncode == 0, proc.stderr

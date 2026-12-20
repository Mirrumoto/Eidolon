import sys
from pathlib import Path
from PIL import Image, ImageDraw

# Canvas & output setup (matches node 41 in text_to_3d_api.json)
WIDTH, HEIGHT = 1536, 1024
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "ComfyUI" / "input" / "3view_wireframe_1536x1024.png"
OUT_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT

# Standard OpenPose BODY_25 / COCO-18 limb colors (RGB)
COLORS = {
    "neck_r_shoulder": (255, 0, 0),
    "neck_l_shoulder": (255, 85, 0),
    "r_upper_arm": (255, 170, 0),
    "r_forearm": (255, 255, 0),
    "l_upper_arm": (170, 255, 0),
    "l_forearm": (85, 255, 0),
    "neck_r_hip": (0, 255, 0),
    "r_thigh": (0, 255, 85),
    "r_calf": (0, 255, 170),
    "neck_l_hip": (0, 255, 255),
    "l_thigh": (0, 170, 255),
    "l_calf": (0, 85, 255),
    "neck_nose": (0, 0, 255),
    "r_eye": (85, 0, 255),
    "r_ear": (170, 0, 255),
    "l_eye": (255, 0, 255),
    "l_ear": (255, 0, 170),
}

JOINT_COLOR = (255, 255, 255)
LINE_W = 11
JOINT_R = 7


def draw_limb(draw: ImageDraw.ImageDraw, p1, p2, color):
    if p1 is None or p2 is None:
        return
    draw.line([p1, p2], fill=color, width=LINE_W)


def draw_joint(draw: ImageDraw.ImageDraw, p, color):
    if p is None:
        return
    x, y = p
    draw.ellipse([x - JOINT_R, y - JOINT_R, x + JOINT_R, y + JOINT_R], fill=color)


def draw_pose(draw: ImageDraw.ImageDraw, cx: int, view: str):
    # Shared vertical anchors scaled 4/3 from 768 -> 1024 (head to toe aligned across all 3 columns)
    y_nose = 149
    y_eye = 131
    y_ear = 139
    y_neck = 233
    y_shoulder = 253
    y_elbow = 393
    y_wrist = 533
    y_hip = 547
    y_knee = 740
    y_ankle = 933

    if view == "front":
        pts = {
            "nose": (cx, y_nose),
            "neck": (cx, y_neck),
            "r_shoulder": (cx - 75, y_shoulder),
            "l_shoulder": (cx + 75, y_shoulder),
            "r_elbow": (cx - 117, y_elbow),
            "l_elbow": (cx + 117, y_elbow),
            "r_wrist": (cx - 157, y_wrist),
            "l_wrist": (cx + 157, y_wrist),
            "r_hip": (cx - 51, y_hip),
            "l_hip": (cx + 51, y_hip),
            "r_knee": (cx - 56, y_knee),
            "l_knee": (cx + 56, y_knee),
            "r_ankle": (cx - 59, y_ankle),
            "l_ankle": (cx + 59, y_ankle),
            "r_eye": (cx - 19, y_eye),
            "l_eye": (cx + 19, y_eye),
            "r_ear": (cx - 37, y_ear),
            "l_ear": (cx + 37, y_ear),
        }
    elif view == "back":
        # Back view: left/right flipped horizontally, no facial keypoints (nose/eyes omitted)
        pts = {
            "nose": None,
            "neck": (cx, y_neck),
            "r_shoulder": (cx + 75, y_shoulder),
            "l_shoulder": (cx - 75, y_shoulder),
            "r_elbow": (cx + 117, y_elbow),
            "l_elbow": (cx - 117, y_elbow),
            "r_wrist": (cx + 157, y_wrist),
            "l_wrist": (cx - 157, y_wrist),
            "r_hip": (cx + 51, y_hip),
            "l_hip": (cx - 51, y_hip),
            "r_knee": (cx + 56, y_knee),
            "l_knee": (cx - 56, y_knee),
            "r_ankle": (cx + 59, y_ankle),
            "l_ankle": (cx - 59, y_ankle),
            "r_eye": None,
            "l_eye": None,
            "r_ear": (cx + 37, y_ear),
            "l_ear": (cx - 37, y_ear),
        }
    elif view == "left":
        # Strict 90-degree left side profile facing left
        pts = {
            "nose": (cx - 43, y_nose),
            "neck": (cx + 5, y_neck),
            "l_shoulder": (cx, y_shoulder),
            "r_shoulder": None,
            "l_elbow": (cx + 11, y_elbow),
            "r_elbow": None,
            "l_wrist": (cx - 3, y_wrist),
            "r_wrist": None,
            "l_hip": (cx + 3, y_hip),
            "r_hip": None,
            "l_knee": (cx - 5, y_knee),
            "r_knee": None,
            "l_ankle": (cx + 5, y_ankle),
            "r_ankle": None,
            "l_eye": (cx - 24, y_eye),
            "r_eye": None,
            "l_ear": (cx + 13, y_ear),
            "r_ear": None,
        }
    else:
        raise ValueError(f"Unknown view: {view}")

    limbs = [
        ("neck", "r_shoulder", "neck_r_shoulder"),
        ("neck", "l_shoulder", "neck_l_shoulder"),
        ("r_shoulder", "r_elbow", "r_upper_arm"),
        ("r_elbow", "r_wrist", "r_forearm"),
        ("l_shoulder", "l_elbow", "l_upper_arm"),
        ("l_elbow", "l_wrist", "l_forearm"),
        ("neck", "r_hip", "neck_r_hip"),
        ("r_hip", "r_knee", "r_thigh"),
        ("r_knee", "r_ankle", "r_calf"),
        ("neck", "l_hip", "neck_l_hip"),
        ("l_hip", "l_knee", "l_thigh"),
        ("l_knee", "l_ankle", "l_calf"),
        ("neck", "nose", "neck_nose"),
        ("nose", "r_eye", "r_eye"),
        ("r_eye", "r_ear", "r_ear"),
        ("nose", "l_eye", "l_eye"),
        ("l_eye", "l_ear", "l_ear"),
    ]

    for a, b, ckey in limbs:
        draw_limb(draw, pts[a], pts[b], COLORS[ckey])

    for name, p in pts.items():
        if p is not None:
            draw_joint(draw, p, JOINT_COLOR)


def main():
    img = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Evenly spaced centers across 1536px width (512px per column)
    draw_pose(draw, cx=256, view="front")
    draw_pose(draw, cx=768, view="left")
    draw_pose(draw, cx=1280, view="back")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_PATH, "PNG")
    print(f"Saved OpenPose 3-view strip to: {OUT_PATH}")


if __name__ == "__main__":
    main()
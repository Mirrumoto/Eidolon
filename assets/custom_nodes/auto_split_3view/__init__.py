import torch
import numpy as np


class AutoSplitThreeViewsByMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "output_size": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64}),
                "padding": ("INT", {"default": 24, "min": 0, "max": 200, "step": 4}),
                "threshold": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 0.9, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("front", "left", "back")
    FUNCTION = "split"
    CATEGORY = "image/transform"

    def _find_three_x_ranges(self, fg_bool, min_width=20):
        h, w = fg_bool.shape
        # Require at least 1% of column height (or 8px) to be foreground
        col_activity = fg_bool.sum(axis=0) > max(8, int(h * 0.01))

        segments = []
        in_seg = False
        start = 0
        for x in range(w):
            if col_activity[x] and not in_seg:
                start = x
                in_seg = True
            elif not col_activity[x] and in_seg:
                if (x - start) >= min_width:
                    segments.append((start, x))
                in_seg = False
        if in_seg and (w - start) >= min_width:
            segments.append((start, w))

        # If more than 3 figures appear, keep the leftmost (front), narrowest middle (side), and rightmost (back)
        if len(segments) > 3:
            left = segments[0]
            right = segments[-1]
            mids = segments[1:-1]
            mid = min(mids, key=lambda s: s[1] - s[0])
            segments = [left, mid, right]

        return segments

    def _center_crop_on_white(self, img_np, fg_bool, x0, x1, output_size, padding):
        h, w, c = img_np.shape
        sub_fg = fg_bool[:, x0:x1]
        ys, xs = np.where(sub_fg)

        if len(ys) == 0:
            return np.ones((output_size, output_size, c), dtype=np.float32)

        y0, y1 = int(ys.min()), int(ys.max()) + 1
        cx0 = max(0, x0 + int(xs.min()) - padding)
        cx1 = min(w, x0 + int(xs.max()) + 1 + padding)
        cy0 = max(0, y0 - padding)
        cy1 = min(h, y1 + padding)

        crop = img_np[cy0:cy1, cx0:cx1, :]
        ch, cw, _ = crop.shape

        canvas = np.ones((output_size, output_size, c), dtype=np.float32)
        scale = min(1.0, output_size / float(max(ch, cw)))
        if scale < 1.0:
            crop_t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0)
            nh = max(1, int(round(ch * scale)))
            nw = max(1, int(round(cw * scale)))
            crop_t = torch.nn.functional.interpolate(
                crop_t, size=(nh, nw), mode="bilinear", align_corners=False
            )
            crop = crop_t.squeeze(0).permute(1, 2, 0).numpy()
            ch, cw, _ = crop.shape

        oy = (output_size - ch) // 2
        ox = (output_size - cw) // 2
        canvas[oy:oy + ch, ox:ox + cw, :] = crop
        return canvas

    def split(self, image, mask, output_size=768, padding=24, threshold=0.15):
        img_np = image[0].cpu().numpy()

        # Detect foreground directly from non-white pixels on the white-composited sheet
        fg_bool = np.min(img_np, axis=2) < 0.96

        ranges = self._find_three_x_ranges(fg_bool)
        print(f"[AutoSplit3View] shape={img_np.shape}, fg_pixels={int(fg_bool.sum())}, detected_ranges={ranges}")

        if len(ranges) < 3:
            w = img_np.shape[1]
            third = w // 3
            ranges = [(0, third), (third, third * 2), (third * 2, w)]
            print(f"[AutoSplit3View] WARNING: <3 segments found, fell back to {ranges}")

        outs = []
        for x0, x1 in ranges:
            sq = self._center_crop_on_white(img_np, fg_bool, x0, x1, output_size, padding)
            outs.append(torch.from_numpy(sq).unsqueeze(0))

        return (outs[0], outs[1], outs[2])


NODE_CLASS_MAPPINGS = {
    "AutoSplitThreeViewsByMask": AutoSplitThreeViewsByMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoSplitThreeViewsByMask": "Auto Split 3 Views (Mask)",
}
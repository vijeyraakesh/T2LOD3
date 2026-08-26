"""
debug_facade_instances.py -- DIAGNOSTIC view for the target-facade isolation.

Runs SAM3 on the wide rectified tile and paints EVERY 'facade' instance a
distinct colour (so we can see how SAM3 split the scene), then overlays the
model-guided calibration outline (red corners / yellow base / blue top / green
box) from frame.json and, per instance, prints + labels the two selection
metrics used by extract_target_facade_sam3.py:

    inside  = |instance & outline| / |instance|      (frac of instance in box)
    covers  = |instance & outline| / |outline|        (frac of box the inst covers)

This is the picture to look at when the target selection or the quadrilateral
fit behaves unexpectedly.

Usage (D:\\sam3\\test venv, run from D:\\sam3\\sam3):
  python debug_facade_instances.py \
    --tile   <..._facade_rectified.jpg> \
    --frame  <..._frame.json> \
    --outline <..._target_mask.png> \
    --out    <dir> --prompt facade "building facade"
"""
import torch
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()  # required by SAM3

import argparse
import colorsys
import json
import os
import numpy as np
import cv2
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def distinct_color(i):
    h = (i * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return np.array([int(r * 255), int(g * 255), int(b * 255)], np.uint8)  # RGB


def uz_to_px(u, z, fr):
    W, H = fr["W"], fr["H"]
    u0, u1, z0, z1 = fr["u0"], fr["u1"], fr["z0"], fr["z1"]
    x = (u - u0) / (u1 - u0) * (W - 1)
    y = (z1 - z) / (z1 - z0) * (H - 1)
    return x, y


def target_rectangle_px(fr):
    total_len, zmin, zmax = fr["total_len"], fr["zmin"], fr["zmax"]
    corners_uz = [(0.0, zmin), (total_len, zmin), (total_len, zmax), (0.0, zmax)]
    return [uz_to_px(u, z, fr) for (u, z) in corners_uz]


def draw_calibration(canvas_bgr, fr, n_edge=12):
    """Draw the calibrate-style outline in BGR (cv2). Mutates canvas."""
    total_len, zmin, zmax = fr["total_len"], fr["zmin"], fr["zmax"]
    (bl, br, tr, tl) = target_rectangle_px(fr)
    pts = np.array([bl, br, tr, tl], np.int32)
    cv2.polylines(canvas_bgr, [pts], True, (0, 255, 0), 3)
    for k in range(n_edge + 1):
        u = (k / n_edge) * total_len
        xb, yb = uz_to_px(u, zmin, fr)
        xt, yt = uz_to_px(u, zmax, fr)
        cv2.circle(canvas_bgr, (int(xb), int(yb)), 6, (0, 255, 255), -1)  # base yellow
        cv2.circle(canvas_bgr, (int(xt), int(yt)), 6, (255, 0, 0), -1)    # top blue
    for (x, y) in (bl, br, tr, tl):
        cv2.circle(canvas_bgr, (int(x), int(y)), 16, (0, 0, 255), -1)     # corner red
        cv2.circle(canvas_bgr, (int(x), int(y)), 16, (255, 255, 255), 2)
    cv2.putText(canvas_bgr, "TARGET FACADE", (int(bl[0]) + 10, int(tl[1]) + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--outline", required=True, help="target_mask.png")
    ap.add_argument("--out", default="./debug_instances")
    ap.add_argument("--prompt", nargs="+", default=["facade", "building facade"])
    ap.add_argument("--conf", type=float, default=0.0,
                    help="drop instances below this score (0 = show all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    image = Image.open(a.tile).convert("RGB")
    W, H = image.size
    img_np = np.array(image)  # RGB

    with open(a.frame) as fh:
        fr = json.load(fh)

    outline = cv2.imread(a.outline, 0)
    outline = cv2.resize(outline, (W, H), interpolation=cv2.INTER_NEAREST) > 127
    outline_area = max(int(outline.sum()), 1)

    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    state = processor.set_image(image)

    # collect every instance across prompts
    rows = []          # (gid, prompt, i, score, inside, covers, area, bm)
    gid = 0
    for prompt in a.prompt:
        out = processor.set_text_prompt(state=state, prompt=prompt)
        masks, scores = out["masks"], out["scores"]
        for i, m in enumerate(masks):
            s = float(scores[i]) if scores is not None else 1.0
            if s < a.conf:
                continue
            bm = (m > 0).squeeze(0).cpu().numpy()
            area = int(bm.sum())
            if area == 0:
                continue
            inter = int((bm & outline).sum())
            inside = inter / area
            covers = inter / outline_area
            rows.append([gid, prompt, i, s, inside, covers, area, bm])
            gid += 1

    # paint each instance a distinct colour (RGB overlay)
    overlay = img_np.copy()
    label_layer = []
    for r in rows:
        g, prompt, i, s, inside, covers, area, bm = r
        col = distinct_color(g)
        overlay[bm] = (0.45 * img_np[bm] + 0.55 * col).astype(np.uint8)
        ys, xs = np.where(bm)
        cx, cy = int(xs.mean()), int(ys.mean())
        label_layer.append((g, cx, cy, s, inside, covers))

    # to BGR for cv2 text + calibration dots
    ov_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    for (g, cx, cy, s, inside, covers) in label_layer:
        txt = f"#{g} s{s:.2f} in{inside:.2f} cov{covers:.2f}"
        cv2.putText(ov_bgr, txt, (cx - 120, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 0), 5)
        cv2.putText(ov_bgr, txt, (cx - 120, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 255, 255), 2)
    draw_calibration(ov_bgr, fr)

    out_path = os.path.join(a.out, "sam3_instances_debug.jpg")
    cv2.imwrite(out_path, ov_bgr)

    # also dump a plain instance-colour map (no dots) for reference
    plain = img_np.copy()
    for r in rows:
        g, *_, bm = r
        plain[bm] = (0.35 * img_np[bm] + 0.65 * distinct_color(g)).astype(np.uint8)
    Image.fromarray(plain).save(os.path.join(a.out, "sam3_instances_plain.jpg"))

    print(f"outline area = {100.0*outline.mean():.1f}% of tile")
    print(f"{len(rows)} instance(s) (conf >= {a.conf}):")
    print(f"{'#':>3} {'prompt':<16} {'score':>6} {'inside':>7} "
          f"{'covers':>7} {'area%':>6}   selected?")
    for r in sorted(rows, key=lambda t: -t[6]):
        g, prompt, i, s, inside, covers, area, bm = r
        sel = (inside >= 0.5 and covers >= 0.15)
        print(f"{g:>3} {prompt:<16} {s:>6.3f} {inside:>7.2f} {covers:>7.2f} "
              f"{100.0*area/(H*W):>6.1f}   {'KEEP' if sel else '-'}")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()

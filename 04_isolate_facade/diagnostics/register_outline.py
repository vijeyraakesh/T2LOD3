"""
register_outline.py -- GENERIC horizontal registration of the model-guided
facade outline to the image.

Problem: the LoD2 footprint projects to a rectangle of RELIABLE WIDTH/HEIGHT but
UNRELIABLE HORIZONTAL POSITION (pano-pose / georeferencing error, ~metres). SAM3
cannot split attached same-style parcels, so the outline is the only left/right
separator -- it must be pixel-accurate.

Fix (1 DOF, no per-building constants): keep the width fixed, slide the outline
horizontally by dx, and pick the dx that best aligns BOTH vertical edges to a
boundary-energy signal E(x):

    E(x) = normalized[ sum_instances |d/dx SAM3_mask| over the facade z-band ]
         + w_img * normalized[ vertical image gradient over the z-band ]

SAM3 per-instance silhouette edges mark true building boundaries (e.g. the
classical/modern seam) and are ~zero inside a continuous facade, so a cue-less
edge (an invisible same-style seam) contributes ~flat energy and cannot mislead;
a mild quadratic prior toward the LoD2 position breaks ties (align to the NEAREST
strong boundary, not the whole-terrace end).

    dx* = argmax_dx  [ Emax(left+dx) + Emax(right+dx) - lambda * (dx_m)^2 ]

Usage (D:\\sam3\\test venv, from D:\\sam3\\sam3):
  python register_outline.py --tile <..._facade_rectified.jpg> \
      --frame <..._frame.json> --out <dir> --prompt facade "building facade"
"""
import torch
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()  # required by SAM3

import argparse
import json
import os
import sys
import numpy as np
import cv2
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
# facade_register.py lives one level up in 04_isolate_facade/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from facade_register import boundary_energy, estimate_shift


def uz_to_px(u, z, fr):
    W, H = fr["W"], fr["H"]
    u0, u1, z0, z1 = fr["u0"], fr["u1"], fr["z0"], fr["z1"]
    x = (u - u0) / (u1 - u0) * (W - 1)
    y = (z1 - z) / (z1 - z0) * (H - 1)
    return x, y


def outline_edges(fr):
    """left_x, right_x, y_top, y_bot (pixels) of the model outline rectangle."""
    total_len, zmin, zmax = fr["total_len"], fr["zmin"], fr["zmax"]
    lx, _ = uz_to_px(0.0, zmin, fr)
    rx, _ = uz_to_px(total_len, zmin, fr)
    _, y_top = uz_to_px(0.0, zmax, fr)
    _, y_bot = uz_to_px(0.0, zmin, fr)
    return int(round(lx)), int(round(rx)), int(round(y_top)), int(round(y_bot))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", default="./register")
    ap.add_argument("--prompt", nargs="+", default=["facade", "building facade"])
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-area", type=float, default=0.03,
                    help="ignore SAM3 instances smaller than this frac of tile")
    ap.add_argument("--range-m", type=float, default=10.0,
                    help="max +/- horizontal search in metres")
    ap.add_argument("--w-img", type=float, default=0.3,
                    help="weight of the image-gradient cue vs SAM3 cue")
    ap.add_argument("--prior-lambda", type=float, default=0.008,
                    help="quadratic prior toward LoD2 position (per m^2)")
    ap.add_argument("--max-res-m", type=float, default=2.5,
                    help="gate: apply the shift only if BOTH corrected edges "
                         "land within this many metres of a boundary")
    ap.add_argument("--edge-win", type=int, default=9,
                    help="max-pool window (px) for edge alignment robustness")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    image = Image.open(a.tile).convert("RGB")
    W, H = image.size
    img_np = np.array(image)
    ppm = fr_ppm = None

    with open(a.frame) as fh:
        fr = json.load(fh)
    ppm = fr.get("px_per_m", 40.0)

    lx, rx, y_top, y_bot = outline_edges(fr)
    Wpx = rx - lx
    y_top = max(0, y_top); y_bot = min(H, y_bot)

    # ---- SAM3 instances -> boundary energy -> gated shift ------------------
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    state = processor.set_image(image)
    inst_masks = []
    for prompt in a.prompt:
        out = processor.set_text_prompt(state=state, prompt=prompt)
        masks, scores = out["masks"], out["scores"]
        for i, m in enumerate(masks):
            s = float(scores[i]) if scores is not None else 1.0
            if s < a.conf:
                continue
            bm = (m > 0).squeeze(0).cpu().numpy()
            if bm.sum() < a.min_area * H * W:
                continue
            inst_masks.append(bm)

    E, _ = boundary_energy(inst_masks, img_np, y_top, y_bot, w_img=a.w_img)
    info = estimate_shift(E, lx, rx, ppm=ppm, range_m=a.range_m,
                          lam=a.prior_lambda, max_res_m=a.max_res_m,
                          edge_win=a.edge_win)
    dx_star = info["dx_px"]
    dx_m = info["dx_m"]
    lp, rp = info["left_boundary"], info["right_boundary"]

    # ---- visualization -----------------------------------------------------
    vis = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR).copy()
    # original outline (red), corrected (green)
    cv2.rectangle(vis, (lx, y_top), (rx, y_bot), (0, 0, 255), 3)
    cv2.rectangle(vis, (lx + dx_star, y_top), (rx + dx_star, y_bot), (0, 255, 0), 4)
    cv2.putText(vis, "LoD2 (raw)", (lx + 8, y_top - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    tag = (f"registered dx={dx_m:+.2f} m [{info['confidence']}]"
           if info["applied"] else
           f"NOT applied [{info['confidence']}] -> kept raw")
    cv2.putText(vis, tag, (lx + dx_star + 8, y_bot + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
    # draw E(x) as a curve along the bottom band
    base = H - 20
    ampl = 260
    prev = None
    for x in range(W):
        y = int(base - E[x] / (E.max() + 1e-9) * ampl)
        if prev is not None:
            cv2.line(vis, (x - 1, prev), (x, y), (0, 200, 255), 1)
        prev = y
    for (px, col) in ((lp, (0, 0, 255)), (rp, (255, 128, 0))):
        if px is not None:
            cv2.line(vis, (px, y_top), (px, base), col, 1)
    cv2.imwrite(os.path.join(a.out, "register_overlay.jpg"), vis)

    # ---- report ------------------------------------------------------------
    print(f"tile {W}x{H}  px_per_m={ppm}  SAM3 instances used={len(inst_masks)}")
    print(f"outline: left={lx} right={rx} width={Wpx}px "
          f"({Wpx/ppm:.2f} m)  z-band rows {y_top}..{y_bot}")
    print(f"search +/- {int(a.range_m*ppm)}px ({a.range_m} m), "
          f"prior_lambda={a.prior_lambda}, max_res={a.max_res_m} m")
    print("-" * 56)
    print(f"ESTIMATED SHIFT dx = {dx_star:+d} px = {dx_m:+.2f} m  "
          f"applied={info['applied']} confidence={info['confidence']}")
    print(f"  reason: {info['reason']}")
    print(f"  best UNGATED dx = {info['best_any_dx_m']:+.2f} m")
    rl = info["res_l_m"]; rr = info["res_r_m"]
    print(f"  corrected left  residual = "
          f"{'n/a' if rl is None else f'{rl:+.2f} m'}")
    print(f"  corrected right residual = "
          f"{'n/a' if rr is None else f'{rr:+.2f} m'}")
    print(f"-> {os.path.join(a.out, 'register_overlay.jpg')}")


if __name__ == "__main__":
    main()

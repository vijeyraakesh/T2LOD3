"""
extract_target_facade_sam3.py -- isolate the TARGET building's facade texture
using SAM3 open-vocabulary segmentation + the model-guided outline gate.

SAM3 grounds "facade" to every facade instance in the tile (target building,
neighbours, background). Each is a clean, sky-excluded, roofline-accurate mask.
We then pick the instance(s) that belong to the TARGET building by overlap with
the geometric outline (target_mask.png from project_building_outline.py):

  target_facade = union of SAM3 'facade' instances whose area lies mostly
                  inside the target outline.

This beats the SemanticSAM+CLIP subtractive approach: SAM3's concept mask
already excludes sky/street and separates neighbours, so we don't fight
glass-reflected sky or bright-panel false positives; the outline only decides
WHICH instance is ours (the attached-neighbour separator).

Usage (from D:\\sam3\\sam3 with the sam3 venv):
  python extract_target_facade_sam3.py \
    --tile   <best_view_tile.jpg> \
    --outline <..._target_mask.png> \
    --out    <dir> --prompt facade
"""
import torch
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()  # required by SAM3

import argparse
import os
import json
import numpy as np
import cv2
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from facade_register import boundary_energy, estimate_shift


def shift_mask_x(mask, dx):
    """Translate a boolean mask horizontally by dx px (zero-fill, no wrap)."""
    if dx == 0:
        return mask
    out = np.zeros_like(mask)
    if dx > 0:
        out[:, dx:] = mask[:, :-dx]
    else:
        out[:, :dx] = mask[:, -dx:]
    return out


def fit_region(mask, mode, outline):
    """Class-agnostic occluder preservation by GEOMETRY. The target facade is a
    (near-)convex region in the rectified tile; any occluder in front of it -- of
    ANY class -- is a hole/notch inside that region, so filling the fitted shape
    preserves it without enumerating occluder types.

      quad  : min-area rectangle of the facade -> 4 corners, filled. Simplest,
              but over-extends at a stepped roofline (sky in the top corners).
      hull  : convex hull of the facade. Fills all concavities/holes; also
              over-extends above a stepped roof.
      vspan : per COLUMN, fill from the top to the bottom facade pixel. Follows
              the real roofline (no sky wedges) yet fills vertical occluders
              (lamp/tree) and notches. Best general default for facades.

    Result is intersected with the outline so it can never bulge into a
    neighbour building.
    """
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mask
    pts = np.vstack([c.reshape(-1, 2) for c in cnts])
    out = np.zeros_like(m)
    if mode == "quad":
        box = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.int32)
        cv2.fillPoly(out, [box], 1)
    elif mode == "hull":
        cv2.fillPoly(out, [cv2.convexHull(pts)], 1)
    elif mode == "vspan":
        ys, xs = np.where(m > 0)
        order = np.argsort(xs)
        xs_s, ys_s = xs[order], ys[order]
        uniq, start = np.unique(xs_s, return_index=True)
        end = np.append(start[1:], len(xs_s))
        for c, s, e in zip(uniq, start, end):
            seg = ys_s[s:e]
            out[seg.min():seg.max() + 1, c] = 1
    else:
        return mask
    out = out.astype(bool)
    if outline is not None:
        out &= outline
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", required=True)
    ap.add_argument("--outline", required=True,
                    help="target_mask.png (facade extent) from stage (c)")
    ap.add_argument("--out", default="./target_facade")
    ap.add_argument("--prompt", nargs="+", default=["facade", "building facade"],
                    help="SAM3 phrase(s); union of all instances found")
    ap.add_argument("--conf", type=float, default=0.4,
                    help="min SAM3 instance score")
    ap.add_argument("--inside-frac", type=float, default=0.5,
                    help="keep an instance only if >= this fraction of its area "
                         "is inside the target outline (drops a neighbour that "
                         "sits mostly OUTSIDE the extent)")
    ap.add_argument("--outline-frac", type=float, default=0.15,
                    help="AND keep only if the instance covers >= this fraction "
                         "of the outline area. This is robust to a mis-"
                         "registered outline: the target still covers most of "
                         "the outline, while a small attached neighbour that "
                         "happens to fall under an offset outline covers little.")
    ap.add_argument("--clip-to-outline", action="store_true",
                    help="also intersect the result with the outline rectangle "
                         "(hard extent). Off = keep SAM3's precise silhouette.")
    ap.add_argument("--fit", default="none",
                    choices=["none", "quad", "hull", "vspan"],
                    help="class-agnostic occluder preservation by fitting a "
                         "geometric shape to the facade (see fit_region). "
                         "vspan recommended -- respects the roofline. Replaces "
                         "needing --preserve-occluders / occluder prompts.")
    ap.add_argument("--fill-occluders", action="store_true",
                    help="preserve occluders IN FRONT of the facade (tree/lamp/"
                         "person): fill holes that are ENCLOSED by facade, so "
                         "their pixels stay in the texture instead of becoming "
                         "black holes. Sky/street/neighbour (outside) are left "
                         "out. Recommended -- a hole loses more facade area.")
    ap.add_argument("--preserve-occluders", action="store_true",
                    help="also DETECT occluders (SAM3) and preserve the ones "
                         "sitting ON the target facade -- catches trees/people "
                         "at the base that touch the street (not enclosed, so "
                         "hole-fill misses them). The atrium void is none of "
                         "these classes, so it stays correctly excluded.")
    ap.add_argument("--occluder-prompts", nargs="+",
                    default=["tree", "person", "street lamp", "pole",
                             "bicycle", "umbrella"],
                    help="SAM3 phrases for foreground occluders to preserve")
    ap.add_argument("--close-px", type=int, default=15,
                    help="with --fill-occluders: morphological close width to "
                         "bridge a thin occluder that just touches an edge so it "
                         "becomes enclosed and gets filled. 0 = pure hole-fill.")
    # ---- generic outline-to-image registration (1-DOF horizontal) ----------
    ap.add_argument("--register", action="store_true",
                    help="correct the LoD2 outline's horizontal offset by "
                         "aligning it (width-locked) to image boundaries "
                         "(SAM3 silhouettes + vertical gradient). GATED: only "
                         "applied if both edges land on boundaries -- else the "
                         "raw outline is kept (safe for standalone buildings / "
                         "cue-less terraces). Fixes attached same-style parcels.")
    ap.add_argument("--frame", default=None,
                    help="optional <id>_frame.json to read px_per_m for "
                         "registration (default 40).")
    ap.add_argument("--reg-range-m", type=float, default=10.0)
    ap.add_argument("--reg-w-img", type=float, default=0.3)
    ap.add_argument("--reg-lambda", type=float, default=0.008)
    ap.add_argument("--reg-max-res-m", type=float, default=2.5,
                    help="gate tolerance: max metres an edge may sit from a "
                         "boundary for the shift to be applied.")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    image = Image.open(a.tile).convert("RGB")
    W, H = image.size
    img_np = np.array(image)

    outline = cv2.imread(a.outline, 0)
    outline = cv2.resize(outline, (W, H), interpolation=cv2.INTER_NEAREST) > 127
    outline_area = int(outline.sum())

    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    state = processor.set_image(image)

    # ---- pass 1: collect every facade instance -----------------------------
    insts = []  # (prompt, i, score, bm, area)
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
            insts.append((prompt, i, s, bm, area))

    # ---- optional generic registration: correct the outline offset ---------
    if a.register:
        ppm = 40.0
        if a.frame and os.path.exists(a.frame):
            with open(a.frame) as fh:
                ppm = json.load(fh).get("px_per_m", 40.0)
        ys, xs = np.where(outline)
        if len(xs):
            lx, rx = int(xs.min()), int(xs.max())
            y_top, y_bot = int(ys.min()), int(ys.max())
            E, _ = boundary_energy([b for (_, _, _, b, _) in insts], img_np,
                                   y_top, y_bot, w_img=a.reg_w_img)
            info = estimate_shift(E, lx, rx, ppm=ppm, range_m=a.reg_range_m,
                                  lam=a.reg_lambda, max_res_m=a.reg_max_res_m)
            dx = info["dx_px"]
            print(f"register: dx={dx:+d}px ({info['dx_m']:+.2f}m) "
                  f"applied={info['applied']} conf={info['confidence']} "
                  f"resL={info['res_l_m']} resR={info['res_r_m']}")
            print(f"          {info['reason']}")
            if info["applied"] and dx != 0:
                raw = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR).copy()
                cv2.rectangle(raw, (lx, y_top), (rx, y_bot), (0, 0, 255), 3)
                cv2.rectangle(raw, (lx+dx, y_top), (rx+dx, y_bot), (0, 255, 0), 4)
                cv2.imwrite(os.path.join(a.out, "register_overlay.jpg"), raw)
                outline = shift_mask_x(outline, dx)
                outline_area = int(outline.sum())

    # ---- pass 2: select target instance(s) by the (registered) outline -----
    target = np.zeros((H, W), bool)
    kept, dropped = [], []
    for (prompt, i, s, bm, area) in insts:
        inter = int((bm & outline).sum())
        inside = inter / area                       # fraction of instance in outline
        covers = inter / max(outline_area, 1)       # fraction of outline covered
        if inside >= a.inside_frac and covers >= a.outline_frac:
            target |= bm
            kept.append((prompt, i, s, inside, covers, area))
        else:
            dropped.append((prompt, i, s, inside, covers, area))

    if a.clip_to_outline:
        target &= outline

    # Class-agnostic geometric occluder preservation (generalises to any object).
    if a.fit != "none":
        n0 = int(target.sum())
        target = fit_region(target, a.fit, outline)
        print(f"fit={a.fit}: {100.0*target.mean():.1f}% of tile "
              f"(+{int(target.sum())-n0} px vs raw facade).")

    # Preserve DETECTED occluders sitting ON the target facade. An occluder is
    # "in front of THIS facade" if it lies inside the target outline AND touches
    # the facade region (adjacent). Trees/people at the base -- which hole-fill
    # misses because they connect to the street -- are recovered here; the
    # atrium void is not a tree/person/lamp, so it is never added.
    if a.preserve_occluders:
        facade_adj = cv2.dilate(target.astype(np.uint8),
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        occ_added = 0
        for prompt in a.occluder_prompts:
            out = processor.set_text_prompt(state=state, prompt=prompt)
            masks, scores = out["masks"], out["scores"]
            for i, m in enumerate(masks):
                s = float(scores[i]) if scores is not None else 1.0
                if s < a.conf:
                    continue
                bm = (m > 0).squeeze(0).cpu().numpy()
                if bm.sum() == 0:
                    continue
                # in front of the target facade: within extent, touching facade
                in_front = bm & outline & (facade_adj > 0)
                if in_front.sum() > 0.2 * bm.sum():   # mostly on the facade
                    target |= bm & outline
                    occ_added += 1
        print(f"preserve-occluders: added {occ_added} occluder instance(s) "
              f"on the facade.")

    # Preserve occluders IN FRONT of the facade: a tree/lamp/person standing in
    # front shows up as a hole ENCLOSED by facade; the sky/street/neighbour are
    # on the OUTSIDE. Flood-fill the background from the border and keep whatever
    # it can't reach -> those enclosed holes get added back (pixels preserved).
    if a.fill_occluders:
        m = target.astype(np.uint8)
        n_before = int(m.sum())
        if a.close_px and a.close_px >= 3:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.close_px, a.close_px))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        # background = not-facade; flood it from a 1px border ring (guaranteed
        # outside the building) so only truly-exterior bg is reached.
        pad = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        ff = (1 - pad).astype(np.uint8)          # 1 = background
        fmask = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
        cv2.floodFill(ff, fmask, (0, 0), 0)      # exterior bg -> 0
        enclosed = ff[1:-1, 1:-1].astype(bool)   # remaining bg = enclosed holes
        target = (m > 0) | enclosed
        print(f"fill-occluders: +{int(target.sum())-n_before} px preserved "
              f"(enclosed occluders in front of facade).")

    tgt = (target.astype(np.uint8)) * 255
    black = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR).copy()
    black[~target] = 0
    rgba = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGRA)
    rgba[:, :, 3] = tgt
    overlay = img_np.copy()
    overlay[target] = (0.45 * img_np[target] +
                       0.55 * np.array([0, 255, 0])).astype(np.uint8)

    cv2.imwrite(os.path.join(a.out, "target_facade_mask.png"), tgt)
    cv2.imwrite(os.path.join(a.out, "target_facade_texture.jpg"), black)
    cv2.imwrite(os.path.join(a.out, "target_facade_texture.png"), rgba)
    Image.fromarray(overlay).save(os.path.join(a.out, "target_facade_overlay.jpg"))

    # Tight, black-bar-free facade crop: the facade texture cropped to the mask
    # bounding box. This is the deliverable for texturing -- run_3D_texturing_flat
    # resizes it to fill the wall quad (no metric frame / dx / fill needed), which
    # generalises to any building. Interior black (atrium void) stays inside the
    # bbox; only the outer black margin/band is removed.
    ys, xs = np.where(target)
    if len(ys):
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        cv2.imwrite(os.path.join(a.out, "target_facade_crop.jpg"),
                    black[y0:y1, x0:x1])
        print(f"tight crop: facade bbox [{x0}:{x1}, {y0}:{y1}] "
              f"({x1-x0}x{y1-y0}) -> target_facade_crop.jpg")

    print(f"KEPT {len(kept)} instance(s) as target facade "
          f"({100.0*target.mean():.1f}% of tile):")
    for p, i, s, ins, cov, ar in sorted(kept, key=lambda t: -t[5]):
        print(f"   [{p}] inst {i}: score={s:.3f} inside={ins:.2f} "
              f"covers_outline={cov:.2f} area={100.0*ar/(H*W):.1f}%")
    print(f"DROPPED {len(dropped)} instance(s) (neighbour/outside):")
    for p, i, s, ins, cov, ar in sorted(dropped, key=lambda t: -t[5]):
        print(f"   [{p}] inst {i}: score={s:.3f} inside={ins:.2f} "
              f"covers_outline={cov:.2f} area={100.0*ar/(H*W):.1f}%")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

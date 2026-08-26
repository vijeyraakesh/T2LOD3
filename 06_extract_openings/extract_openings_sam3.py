"""
extract_openings_sam3.py -- window AND door extraction on an isolated facade crop
using SAM3 open-vocabulary segmentation.

Same role as extract_windows_rfdetr.py, but replaces the locally fine-tuned
RF-DETR-Seg-Nano with SAM3. RF-DETR was trained small to fit a 4 GB laptop GPU
(and its `door` class does not generalise -- 0 doors found on both validated
buildings); SAM3 needs ~4.6 GB but grounds arbitrary noun phrases, so on a
GPU with headroom it covers windows and doors in one script.

Runs on the facade CROP produced by extract_target_facade_sam3.py
(target_facade_crop.jpg) -- the same image run_3D_texturing_flat.py maps onto the
LoD2 wall -- so polygons are in the crop's pixel frame and project 1:1 onto the
wall via project_openings_to_wall.py.

Emits (into --out dir), one set per class actually requested:
  windows_mask.png / windows_overlay.png / windows_polys.json
  doors_mask.png   / doors_overlay.png   / doors_polys.json
where *_polys.json is EXACTLY the extract_windows_rfdetr.py contract --
  {"image":[W,H], "polys":[[[x,y],...], ...]}
-- one simplified external contour per instance in crop pixels, so the whole
downstream chain (project_openings_to_wall.py --regularize --grid_snap ->
final_export_citygml.py --cut_holes) consumes it unchanged.

TWO THINGS THAT MATTER HERE AND NOT IN THE FACADE EXTRACTOR:

  * TILING (--tile_px, on by default). SAM3 always resizes its input to 1008x1008
    internally. A facade is ONE big object so that costs the facade extractor
    nothing, but windows are many small objects: on a 6000 px wide crop each
    window lands on a handful of pixels and recall collapses. Splitting the crop
    into overlapping ~1008 px tiles gives every window the full budget. This does
    NOT reduce VRAM (SAM3 resizes regardless -- see the retrospective's 4 GB
    ceiling); it is purely a recall fix.

  * CROSS-PROMPT / CROSS-TILE NMS (--nms_iou). Doors use several phrases
    ("door", "entrance", "glass door") and tiles overlap, so the same opening is
    detected repeatedly. SAM3 has no NMS knob of its own, so we dedup here by
    mask IoU. Downstream --regularize/--merge_iou also merges overlaps, but the
    hole-cutting export needs a genuinely disjoint set, so dedup early.

Usage (SAM3 venv, e.g. D:\\sam3\\test\\Scripts\\python.exe):
  python extract_openings_sam3.py --crop <...>/target_facade_crop.jpg --out <dir>
  python extract_openings_sam3.py --crop <...> --out <dir> --classes window door

Then, per class:
  python ../07_texture_wall/project_openings_to_wall.py \
    --crop <...>/target_facade_crop.jpg --polys <out>/windows_polys.json \
    --frame <...>/<id>_<wall>_frame.json --class window \
    --regularize --grid_snap --out <dir>
"""
import torch
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()  # required by SAM3

import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# default noun phrases per class. Windows are one unambiguous concept; doors need
# several because SAM3 grounds "door" inconsistently on glazed shopfronts.
DEFAULT_PROMPTS = {
    "window": ["window"],
    "door": ["door", "entrance", "glass door"],
}
COLORS = {"window": np.array([255, 255, 0], np.uint8),     # yellow (as RF-DETR)
          "door": np.array([0, 200, 255], np.uint8)}       # cyan


class Inst:
    """One detected instance, stored as a LOCAL submask + origin.

    A full-frame boolean mask per instance would be ~24 MB on a 6000x4000 crop,
    so a few hundred instances would not fit in RAM. Bounding-box + submask keeps
    it proportional to the opening's actual size.
    """

    __slots__ = ("score", "prompt", "x0", "y0", "sub", "area")

    def __init__(self, score, prompt, x0, y0, sub):
        self.score = float(score)
        self.prompt = prompt
        self.x0, self.y0 = int(x0), int(y0)
        self.sub = sub
        self.area = int(sub.sum())

    @property
    def box(self):
        h, w = self.sub.shape
        return self.x0, self.y0, self.x0 + w, self.y0 + h


def from_full_mask(bm, score, prompt, ox=0, oy=0):
    """Crop a full-tile boolean mask to its bbox -> Inst in FULL-image coords."""
    ys, xs = np.where(bm)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return Inst(score, prompt, x0 + ox, y0 + oy, bm[y0:y1, x0:x1].copy())


def iou(a, b):
    """Mask IoU between two Insts, computed on their overlapping region only."""
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    sa = a.sub[iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
    sb = b.sub[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
    inter = int(np.logical_and(sa, sb).sum())
    if inter == 0:
        return 0.0
    return inter / float(a.area + b.area - inter)


def nms(insts, thresh):
    """Greedy mask-IoU NMS, highest score first. Dedups repeated detections of the
    same opening across overlapping tiles and across synonym prompts."""
    kept = []
    for inst in sorted(insts, key=lambda i: -i.score):
        if all(iou(inst, k) < thresh for k in kept):
            kept.append(inst)
    return kept


def tile_origins(W, H, tile_px, overlap):
    """Top-left corners of overlapping tiles covering WxH.

    The last tile in each axis is pulled BACK to sit flush with the edge rather
    than being a narrow remainder, so no opening is only ever seen in a sliver.
    """
    if tile_px <= 0 or (W <= tile_px and H <= tile_px):
        return [(0, 0)], W, H
    stride = max(1, int(round(tile_px * (1.0 - overlap))))
    xs = list(range(0, max(1, W - tile_px + 1), stride))
    ys = list(range(0, max(1, H - tile_px + 1), stride))
    if not xs or xs[-1] != W - tile_px:
        xs.append(max(0, W - tile_px))
    if not ys or ys[-1] != H - tile_px:
        ys.append(max(0, H - tile_px))
    return [(x, y) for y in sorted(set(ys)) for x in sorted(set(xs))], \
        min(tile_px, W), min(tile_px, H)


def detect(processor, image, prompts, conf, tile_px, overlap, verbose=True):
    """Run SAM3 for each prompt over each tile; return Insts in full-image coords.

    processor is anything exposing set_image(PIL) -> state and
    set_text_prompt(state=..., prompt=...) -> {"masks","scores"} (the
    Sam3Processor contract), which is also the seam the offline self-test stubs.
    """
    W, H = image.size
    origins, tw, th = tile_origins(W, H, tile_px, overlap)
    if verbose and len(origins) > 1:
        print(f"tiling: {len(origins)} tile(s) of {tw}x{th} over {W}x{H} "
              f"(overlap {overlap:.0%})")
    insts = []
    for ti, (ox, oy) in enumerate(origins):
        sub_img = image if len(origins) == 1 else image.crop((ox, oy, ox + tw, oy + th))
        state = processor.set_image(sub_img)
        for prompt in prompts:
            out = processor.set_text_prompt(state=state, prompt=prompt)
            masks, scores = out["masks"], out["scores"]
            for i, m in enumerate(masks):
                s = float(scores[i]) if scores is not None else 1.0
                if s < conf:
                    continue
                bm = np.asarray((m > 0).squeeze(0).cpu().numpy()
                                if hasattr(m, "cpu") else (m > 0).squeeze())
                inst = from_full_mask(bm, s, prompt, ox, oy)
                if inst is not None:
                    insts.append(inst)
        if verbose and len(origins) > 1:
            print(f"  tile {ti + 1}/{len(origins)} at ({ox},{oy}): "
                  f"{len(insts)} raw instance(s) so far")
    return insts


def touches_tile_edge(inst, W, H, origins, tw, th, pad=2):
    """True if the instance is flush against an INTERIOR tile seam, i.e. it was
    probably cut in half by tiling. Such fragments are dropped when a better,
    uncut detection of the same opening survives NMS from the neighbouring tile."""
    if len(origins) <= 1:
        return False
    x0, y0, x1, y1 = inst.box
    for ox, oy in origins:
        for edge, lo, hi, interior in ((x0, ox, ox + tw, ox > 0),
                                       (x1, ox, ox + tw, ox + tw < W),
                                       (y0, oy, oy + th, oy > 0),
                                       (y1, oy, oy + th, oy + th < H)):
            if interior and lo <= edge <= hi and (
                    abs(edge - lo) <= pad or abs(edge - hi) <= pad):
                return True
    return False


def to_polys(insts, min_area, approx_frac, W, H):
    """Largest external contour per instance -> simplified polygon in crop pixels.
    Mirrors extract_windows_rfdetr.py exactly so the JSON contract is identical."""
    polys, keep = [], []
    for inst in insts:
        if inst.area < min_area:
            continue
        bm = inst.sub.astype(np.uint8)
        cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < min_area:
            continue
        eps = approx_frac * cv2.arcLength(c, True)
        poly = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        poly = poly + np.array([inst.x0, inst.y0])          # local -> full crop
        np.clip(poly, [0, 0], [W - 1, H - 1], out=poly)
        polys.append(poly.astype(int).tolist())
        keep.append(inst)
    return polys, keep


def write_class(out_dir, cls, img, polys, insts, W, H):
    """mask / overlay / polys.json for one class, RF-DETR-compatible names."""
    stem = cls + "s"                                        # window -> windows
    mask_union = np.zeros((H, W), np.uint8)
    overlay = img.copy()
    color = COLORS.get(cls, np.array([255, 0, 255], np.uint8))
    for inst in insts:
        x0, y0, x1, y1 = inst.box
        region = mask_union[y0:y1, x0:x1]
        region[inst.sub] = 255
        ov = overlay[y0:y1, x0:x1]
        ov[inst.sub] = (0.5 * ov[inst.sub] + 0.5 * color).astype(np.uint8)
    Image.fromarray(mask_union).save(os.path.join(out_dir, f"{stem}_mask.png"))
    Image.fromarray(overlay).save(os.path.join(out_dir, f"{stem}_overlay.png"))
    with open(os.path.join(out_dir, f"{stem}_polys.json"), "w") as fh:
        json.dump({"image": [W, H], "polys": polys}, fh)
    print(f"{cls}: {len(polys)} kept -> {stem}_mask.png / {stem}_overlay.png / "
          f"{stem}_polys.json")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crop", required=True,
                    help="isolated facade crop (target_facade_crop.jpg)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--classes", nargs="+", default=["window", "door"],
                    choices=["window", "door"],
                    help="which opening classes to extract (one file set each)")
    ap.add_argument("--window_prompt", nargs="+", default=DEFAULT_PROMPTS["window"],
                    help="SAM3 phrase(s) for windows")
    ap.add_argument("--door_prompt", nargs="+", default=DEFAULT_PROMPTS["door"],
                    help="SAM3 phrase(s) for doors (union, then NMS)")
    ap.add_argument("--conf", type=float, default=0.4,
                    help="min SAM3 instance score (same default as the facade "
                         "extractor)")
    ap.add_argument("--nms_iou", type=float, default=0.5,
                    help="dedup threshold across tiles and synonym prompts")
    ap.add_argument("--tile_px", type=int, default=1008,
                    help="tile size for detection; SAM3 resizes to 1008 so this "
                         "keeps small openings resolvable. 0 disables tiling.")
    ap.add_argument("--tile_overlap", type=float, default=0.25,
                    help="fractional overlap between tiles")
    ap.add_argument("--keep_edge_fragments", action="store_true",
                    help="do NOT drop instances flush against an interior tile "
                         "seam (they are usually half-openings cut by tiling)")
    ap.add_argument("--min_area_frac", type=float, default=2e-5,
                    help="drop instances smaller than this fraction of the crop. "
                         "Lower than the RF-DETR default because tiling makes "
                         "genuinely small windows detectable.")
    ap.add_argument("--approx_frac", type=float, default=0.01,
                    help="approxPolyDP epsilon as a fraction of contour perimeter")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    image = Image.open(a.crop).convert("RGB")
    W, H = image.size
    img = np.array(image)
    min_area = a.min_area_frac * W * H
    print(f"crop {W}x{H}, min instance area {min_area:.0f} px")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = build_sam3_image_model()
    processor = Sam3Processor(model)

    origins, tw, th = tile_origins(W, H, a.tile_px, a.tile_overlap)
    prompts_for = {"window": a.window_prompt, "door": a.door_prompt}

    for cls in a.classes:
        prompts = prompts_for[cls]
        print(f"\n--- {cls}: prompts {prompts} ---")
        insts = detect(processor, image, prompts, a.conf, a.tile_px, a.tile_overlap)
        print(f"raw instances: {len(insts)}")
        insts = nms(insts, a.nms_iou)
        print(f"after NMS(iou>={a.nms_iou}): {len(insts)}")
        if not a.keep_edge_fragments:
            before = len(insts)
            insts = [i for i in insts
                     if not touches_tile_edge(i, W, H, origins, tw, th)]
            if before != len(insts):
                print(f"dropped {before - len(insts)} tile-seam fragment(s)")
        polys, insts = to_polys(insts, min_area, a.approx_frac, W, H)
        write_class(a.out, cls, img, polys, insts, W, H)

    if torch.cuda.is_available():
        print(f"\npeak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()

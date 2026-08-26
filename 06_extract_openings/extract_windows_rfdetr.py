"""
extract_windows_rfdetr.py -- window extraction on an isolated facade crop using
our own locally fine-tuned RF-DETR-Seg-Nano checkpoint (see train_rfdetr_local.py
/ merge_coco_datasets.py). Fully offline: no API key, no network.

Runs on the facade CROP produced by extract_target_facade_sam3.py
(target_facade_crop.jpg) -- the same image that run_3D_texturing_flat.py maps
onto the LoD2 wall -- so window polygons are in the crop's pixel frame and can be
projected 1:1 onto the wall by project_openings_to_wall.py.

Emits (into --out dir):
  windows_mask.png     binary union of window masks (white = window)
  windows_overlay.png  crop with window instances tinted (visual check)
  windows_polys.json   {"image":[W,H], "polys":[[[x,y],...], ...]} one simplified
                       external contour per window instance, in crop pixels.

RF-DETR-Seg-Nano is tiny (~1 GB VRAM here) so it fits the 4 GB GPU where the SAM3
door path does not. The merged checkpoint also has a `door` class, but it does
not generalise to these buildings (confirmed in claude_main.md), so only `window`
is exported here.

Usage (Texture2LoD3\test or D:\sam3\test venv, cwd D:\sam3\sam3):
  python extract_windows_rfdetr.py --crop <...>/target_facade_crop.jpg --out <dir>
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
import rfdetr

# training class order of rfdetr_local_train_with_doors/checkpoint_best_total.pth
CLASSES = ("objects,balcony-fence,car,facade,fence,non-building-infrastructure,"
           "shop,street,traffic-infrastructure,vegetation,window,door").split(",")
WINDOW_COLOR = np.array([255, 255, 0], np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", required=True, help="isolated facade crop (target_facade_crop.jpg)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--weights",
                    default="rfdetr_local_train_with_doors/checkpoint_best_total.pth")
    ap.add_argument("--conf", type=float, default=0.3, help="min instance confidence")
    ap.add_argument("--min-area-frac", type=float, default=2e-4,
                    help="drop window instances smaller than this fraction of the image")
    ap.add_argument("--approx-frac", type=float, default=0.01,
                    help="approxPolyDP epsilon as a fraction of contour perimeter")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = rfdetr.RFDETRSegNano(pretrain_weights=a.weights)
    image = Image.open(a.crop).convert("RGB")
    W, H = image.size
    img = np.array(image)
    res = model.predict(image, threshold=a.conf)

    min_area = a.min_area_frac * W * H
    mask_union = np.zeros((H, W), np.uint8)
    overlay = img.copy()
    polys = []
    kept = 0
    for cid, conf, m in zip(res.class_id, res.confidence, res.mask):
        if CLASSES[cid].lower() != "window":
            continue
        bm = m.astype(np.uint8)
        if bm.sum() < min_area:
            continue
        cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < min_area:
            continue
        eps = a.approx_frac * cv2.arcLength(c, True)
        poly = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        polys.append(poly.astype(int).tolist())
        mask_union[bm.astype(bool)] = 255
        overlay[bm.astype(bool)] = (
            0.5 * overlay[bm.astype(bool)] + 0.5 * WINDOW_COLOR).astype(np.uint8)
        kept += 1

    Image.fromarray(mask_union).save(os.path.join(a.out, "windows_mask.png"))
    Image.fromarray(overlay).save(os.path.join(a.out, "windows_overlay.png"))
    with open(os.path.join(a.out, "windows_polys.json"), "w") as fh:
        json.dump({"image": [W, H], "polys": polys}, fh)

    print(f"windows kept: {kept} (conf>={a.conf}, min_area_frac={a.min_area_frac})")
    if torch.cuda.is_available():
        print(f"peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print(f"wrote windows_mask.png / windows_overlay.png / windows_polys.json to {a.out}")


if __name__ == "__main__":
    main()

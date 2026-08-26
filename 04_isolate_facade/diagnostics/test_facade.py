"""
test_facade.py -- probe SAM3's open-vocabulary "facade" grounding for the
Texture2LoD3 target-building isolation task.

SAM3 grounds a NOUN PHRASE to all matching instances. We want the target
building's facade as one (or few) instance masks, so we can later pick the
instance overlapping the geometric outline and drop neighbours/sky/street.

Usage:
  python test_facade.py --image <tile.jpg> --out <dir> \
      --prompts "building facade" "facade" "glass building facade"
"""
import torch
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()  # required by SAM3

import argparse
import colorsys
import os
import numpy as np
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def distinct_color(i):
    h = (i * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return np.array([int(r * 255), int(g * 255), int(b * 255)], np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--prompts", nargs="+",
                    default=["building facade", "facade"])
    ap.add_argument("--conf", type=float, default=0.0,
                    help="drop instances below this score")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    image = Image.open(a.image).convert("RGB")
    W, H = image.size
    img_np = np.array(image)
    state = processor.set_image(image)

    for prompt in a.prompts:
        out = processor.set_text_prompt(state=state, prompt=prompt)
        masks = out["masks"]
        scores = out["scores"]
        mask_rgb = np.zeros((H, W, 3), np.uint8)
        kept = []
        for i, m in enumerate(masks):
            s = float(scores[i]) if scores is not None else 1.0
            if s < a.conf:
                continue
            bm = (m > 0).squeeze(0).cpu().numpy()
            mask_rgb[bm] = distinct_color(i)
            kept.append((i, s, int(bm.sum())))
        overlay = img_np.copy()
        cov = mask_rgb.any(-1)
        overlay[cov] = (0.45 * img_np[cov] + 0.55 * mask_rgb[cov]).astype(np.uint8)
        slug = prompt.replace(" ", "_")
        Image.fromarray(overlay).save(os.path.join(a.out, f"facade_{slug}_overlay.jpg"))
        # union mask (all instances) as a single-channel png
        Image.fromarray((cov * 255).astype(np.uint8)).save(
            os.path.join(a.out, f"facade_{slug}_mask.png"))
        print(f"\n=== prompt '{prompt}': {len(masks)} instances, "
              f"{len(kept)} kept (>={a.conf}) ===")
        for i, s, area in sorted(kept, key=lambda t: -t[2])[:12]:
            print(f"   inst {i}: score={s:.3f}  area={100.0*area/(H*W):.1f}% of tile")


if __name__ == "__main__":
    main()

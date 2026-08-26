"""
project_building_outline.py  --  STEP (c): mark the target building in the tile.

The rectified tile is model-guided: build_facade_grid() laid the wall onto a
known (arc-length u, height z) grid and padded ~margin_frac on all four sides.
So the target building's facade occupies an EXACTLY known rectangle inside the
tile -- we don't have to guess it from pixels.

This script reads the tile's frame.json sidecar and draws that rectangle back
onto the tile as calibrate_projection-style dots + outline, and writes:

  <id>_outline_overlay.jpg   tile + red corner dots / yellow base / blue top
                             / green side edges  (for you to eyeball alignment)
  <id>_target_mask.png       filled white rectangle = the target facade region
                             (fed to segmentation to keep ONLY this building)
  <id>_outline.json          pixel corners + bbox of the target region

Downstream (stage 04) segments the WHOLE clean tile, then keeps/clips segments
by <id>_target_mask.png:  segmentation decides top/bottom/occluder boundaries,
this outline decides LEFT/RIGHT -- the only separator for attached neighbours.

Why a rectangle and not the true roofline: vertically the tile models the wall
as z in [zmin,zmax], so the modelled facade IS a rectangle. Real roofline
steps / atrium voids that fall inside it are sky, and segmentation drops them.
Pass --gml to instead project the true wall polygon for a tighter silhouette.
"""
import os
import json
import argparse
import numpy as np
import cv2


def load_frame(frame_json):
    with open(frame_json) as fh:
        return json.load(fh)


def uz_to_px(u, z, fr):
    """Inverse of build_facade_grid: (arc-length u, height z) -> (x, y) pixel.
    Columns span u0..u1 across W; rows span z1(top)..z0(bottom) across H."""
    W, H = fr["W"], fr["H"]
    u0, u1, z0, z1 = fr["u0"], fr["u1"], fr["z0"], fr["z1"]
    x = (u - u0) / (u1 - u0) * (W - 1)
    y = (z1 - z) / (z1 - z0) * (H - 1)
    return x, y


def target_rectangle_px(fr):
    """The 4 facade corners (bl, br, tr, tl) in tile pixels, from frame bounds."""
    total_len, zmin, zmax = fr["total_len"], fr["zmin"], fr["zmax"]
    corners_uz = [(0.0, zmin), (total_len, zmin), (total_len, zmax), (0.0, zmax)]
    return [uz_to_px(u, z, fr) for (u, z) in corners_uz]


def draw_overlay(tile, fr, n_edge=12):
    """calibrate_projection-style overlay: red corners, yellow base, blue top,
    green sides."""
    canvas = tile.copy()
    total_len, zmin, zmax = fr["total_len"], fr["zmin"], fr["zmax"]
    (bl, br, tr, tl) = target_rectangle_px(fr)

    # outline rectangle
    pts = np.array([bl, br, tr, tl], np.int32)
    cv2.polylines(canvas, [pts], True, (0, 255, 0), 3)

    # base (yellow) + top (blue) edge sample dots
    for k in range(n_edge + 1):
        t = k / n_edge
        u = t * total_len
        xb, yb = uz_to_px(u, zmin, fr)
        xt, yt = uz_to_px(u, zmax, fr)
        cv2.circle(canvas, (int(xb), int(yb)), 6, (0, 255, 255), -1)   # base
        cv2.circle(canvas, (int(xt), int(yt)), 6, (255, 0, 0), -1)     # top
    # corners (red, big)
    for (x, y) in (bl, br, tr, tl):
        cv2.circle(canvas, (int(x), int(y)), 16, (0, 0, 255), -1)
        cv2.circle(canvas, (int(x), int(y)), 16, (255, 255, 255), 2)
    cv2.putText(canvas, "TARGET FACADE", (int(bl[0]) + 10, int(tl[1]) + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    return canvas


def target_mask(tile_shape, fr):
    """White (255) inside the target facade rectangle, else 0."""
    H, W = tile_shape[:2]
    mask = np.zeros((H, W), np.uint8)
    pts = np.array(target_rectangle_px(fr), np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def project_gml_walls(fr, gml_path):
    """Optional tighter silhouette: project the target building's WallSurface
    polygons into (u,z) pixel space and return a list of Nx2 pixel rings.
    Uses the base_poly stored in frame.json for arc-length; a wall vertex's
    arc-length is the projection of its (E,N) onto that base polyline."""
    import xml.etree.ElementTree as ET
    base = np.asarray(fr["base_poly"], float)
    seg = np.diff(base, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0], np.cumsum(seglen)])

    def arclen_of(en):
        # closest point on the base polyline -> its arc length
        best_u, best_d = 0.0, 1e18
        for i in range(len(seg)):
            a = base[i]; d = seg[i]; L2 = seglen[i] ** 2 + 1e-9
            t = np.clip(np.dot(en - a, d) / L2, 0, 1)
            proj = a + t * d
            dist = np.hypot(*(en - proj))
            if dist < best_d:
                best_d, best_u = dist, cum[i] + t * seglen[i]
        return best_u

    def ln(t):
        return t.split('}')[-1] if '}' in t else t
    root = ET.parse(gml_path).getroot()
    rings = []
    for w in root.iter():
        if ln(w.tag) != 'WallSurface':
            continue
        for e in w.iter():
            if ln(e.tag) == 'posList' and e.text:
                v = list(map(float, e.text.split()))
                pts3 = [(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), 3)]
                ring = []
                for (E, N, Z) in pts3:
                    u = arclen_of(np.array([E, N]))
                    ring.append(uz_to_px(u, Z, fr))
                rings.append(np.array(ring))
                break
    return rings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tile', required=True, help='rectified best-view tile')
    ap.add_argument('--frame', required=True, help='<id>_frame.json sidecar')
    ap.add_argument('--out', default='.', help='output folder')
    ap.add_argument('--id', default=None, help='output basename (default from frame)')
    ap.add_argument('--gml', default=None,
                    help='optional: project true wall polygons for a tighter '
                         'silhouette (roofline/voids) instead of the rectangle')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    fr = load_frame(a.frame)
    bid = a.id or fr.get("building_id", "target")
    tile = cv2.imread(a.tile)
    if tile is None:
        raise FileNotFoundError(a.tile)
    if (tile.shape[1], tile.shape[0]) != (fr["W"], fr["H"]):
        print(f"WARNING: tile {tile.shape[1]}x{tile.shape[0]} != frame "
              f"{fr['W']}x{fr['H']}; overlay may be misaligned.")

    overlay = draw_overlay(tile, fr)
    if a.gml:
        rings = project_gml_walls(fr, a.gml)
        mask = np.zeros(tile.shape[:2], np.uint8)
        for ring in rings:
            cv2.fillPoly(mask, [ring.astype(np.int32)], 255)
            cv2.polylines(overlay, [ring.astype(np.int32)], True, (0, 165, 255), 2)
        print(f"Projected {len(rings)} wall polygon(s) for tight silhouette.")
    else:
        mask = target_mask(tile.shape, fr)

    corners = target_rectangle_px(fr)
    xs = [c[0] for c in corners]; ys = [c[1] for c in corners]
    meta = {
        "building_id": bid,
        "corners_px": [[float(x), float(y)] for (x, y) in corners],
        "bbox_px": [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))],
        "W": fr["W"], "H": fr["H"], "margin_frac": fr.get("margin_frac"),
    }
    p_ov = os.path.join(a.out, f"{bid}_outline_overlay.jpg")
    p_mk = os.path.join(a.out, f"{bid}_target_mask.png")
    p_js = os.path.join(a.out, f"{bid}_outline.json")
    cv2.imwrite(p_ov, overlay)
    cv2.imwrite(p_mk, mask)
    with open(p_js, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Saved overlay -> {p_ov}")
    print(f"Saved mask    -> {p_mk}  ({100.0*(mask>0).mean():.1f}% of tile)")
    print(f"Saved json    -> {p_js}")


if __name__ == "__main__":
    main()

"""
project_openings_to_wall.py -- map window/door opening polygons detected on the
isolated facade CROP into 3D LoD3 opening geometry on the LoD2 wall.

It REPLAYS the exact texture chain that run_3D_texturing_flat.py's default recipe
(`--wall_shape lod2`, no --wall_frame) applies to the crop:

    crop -> crop_to_content -> resize(W,H) -> deskew_to_content

then maps each opening-polygon point through the SAME crop-bbox + resize + deskew,
and finally through the wall's linear UV->3D parametrisation (the identical one in
build_lod2_outline_mesh):

    uf = px/W,  zf = 1 - py/H
    P3D = base_poly[0] + uf*(base_poly[1]-base_poly[0]),  z = zmin + zf*(zmax-zmin)
    UV  = (uf, zf)                      # into the same wall texture

so an opening lands exactly on top of the same facade pixels the wall is textured
with. Reads the wall's frame.json sidecar (base_poly / zmin / zmax / W / H) written
by run_3D_texturing_flat.py, so there is no frame drift.

NOTE: the crop_to_content bbox and the deskew matrix below MUST stay identical to
run_3D_texturing_flat.py (crop_to_content / deskew_to_content). They are pure,
deterministic functions of the crop image, so replaying them reproduces the exact
texture geometry without re-running or importing the texturer.

Emits (into --out):
  <id>_<wall>_openings.json   {"wall_name","class","base_poly","zmin","zmax",
                               "W","H","openings":[{"ring":[[e,n,z],...],
                               "uv":[[u,v],...]}, ...]}
  openings_check.png          the deskewed wall texture with projected polygons
                              drawn on top (visual alignment check)

Usage:
  python project_openings_to_wall.py \
    --crop  <...>/target_facade_crop.jpg \
    --polys <...>/windows_polys.json \
    --frame <...>/<id>_<wall>_frame.json \
    --class window --out <dir>
"""
import argparse
import json
import os

import cv2
import numpy as np


def _snap1d(vals, tol):
    """Greedy 1D clustering: snap each value to the running mean of its cluster
    (any value within `tol` joins). Used to align window rectangle edges to shared
    vertical/horizontal facade lines. Returns a new array, same order."""
    vals = np.asarray(vals, float)
    out = vals.copy()
    order = np.argsort(vals)
    clusters = []                                    # list of (member_indices, mean)
    for i in order:
        if clusters and abs(vals[i] - clusters[-1][1]) <= tol:
            clusters[-1][0].append(i)
            clusters[-1][1] = np.mean(vals[clusters[-1][0]])
        else:
            clusters.append([[i], vals[i]])
    for members, mean in clusters:
        out[members] = mean
    return out


def _merge_overlaps(rects, iou_thr=0.2):
    """Merge overlapping regularised rectangles into their union so the opening set
    is DISJOINT (a hard requirement for valid interior-ring holes, and correct even
    for coplanar surfaces). rect = [umin, umax, zmin, zmax]. Repeats to fixpoint."""
    rects = [list(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out, used = [], [False] * len(rects)
        for i in range(len(rects)):
            if used[i]:
                continue
            a = rects[i]
            for j in range(i + 1, len(rects)):
                if used[j]:
                    continue
                b = rects[j]
                iw = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
                ih = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
                inter = iw * ih
                area_a = (a[1]-a[0])*(a[3]-a[2])
                area_b = (b[1]-b[0])*(b[3]-b[2])
                ua = area_a + area_b - inter
                # merge on real IoU overlap OR any non-trivial sliver overlap
                # (edge-touching gives inter==0, so grid-adjacent rects don't merge;
                # a positive-area overlap would be an invalid interior-ring hole).
                sliver = inter > 0.02 * min(area_a, area_b)
                if inter > 0 and (ua > 0 and inter / ua > iou_thr or sliver):
                    a = [min(a[0], b[0]), max(a[1], b[1]),
                         min(a[2], b[2]), max(a[3], b[3])]
                    used[j] = True
                    changed = True
            out.append(a)
            used[i] = True
        rects = out
    return np.array(rects)


def content_bbox(img, thr=6):
    """Bounding box (x0,y0,x1,y1) of non-black content -- matches
    run_3D_texturing_flat.crop_to_content."""
    nonblack = img.max(2) > thr
    ys, xs = np.where(nonblack)
    if len(ys) == 0:
        return 0, 0, img.shape[1] - 1, img.shape[0] - 1
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def deskew_matrix(img, thr=10):
    """Perspective matrix that warps the facade content quad to fill the frame --
    matches run_3D_texturing_flat.deskew_to_content. Returns (M or None, (W,H))."""
    H, W = img.shape[:2]
    mask = (img.max(2) > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, (W, H)
    c = max(cnts, key=cv2.contourArea)
    ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2)
    if len(ap) != 4:
        ap = cv2.boxPoints(cv2.minAreaRect(c))
    ap = ap.astype(np.float32)
    s = ap.sum(1)
    d = ap[:, 0] - ap[:, 1]
    src = np.array([ap[np.argmin(s)], ap[np.argmax(d)],
                    ap[np.argmax(s)], ap[np.argmin(d)]], np.float32)  # TL,TR,BR,BL
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    return cv2.getPerspectiveTransform(src, dst), (W, H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", required=True, help="the facade crop the wall was textured from")
    ap.add_argument("--polys", required=True, help="windows_polys.json (crop-pixel polygons)")
    ap.add_argument("--frame", required=True, help="<id>_<wall>_frame.json from the texturer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--class", dest="cls", default="window", choices=["window", "door"])
    ap.add_argument("--no_crop_content", action="store_true", help="match texturer --no_crop_content")
    ap.add_argument("--no_deskew", action="store_true", help="match texturer --no_deskew")
    ap.add_argument("--regularize", action="store_true",
                    help="replace each rough opening contour with its axis-aligned "
                         "(u,z) bounding RECTANGLE -- 'perfect shape' openings.")
    ap.add_argument("--grid_snap", action="store_true",
                    help="with --regularize: snap rectangle edges (left/right/top/"
                         "bottom) to shared lines so aligned windows line up into a "
                         "clean facade grid (the paper's 're-projection result').")
    ap.add_argument("--snap_m", type=float, default=0.5,
                    help="grid_snap edge-clustering tolerance in metres (default 0.5).")
    ap.add_argument("--min_wh_m", type=float, default=0.3,
                    help="drop regularised rectangles narrower/shorter than this (m).")
    ap.add_argument("--no_merge", action="store_true",
                    help="with --regularize: keep overlapping rectangles instead of "
                         "merging them into disjoint unions (holes need disjoint).")
    ap.add_argument("--merge_iou", type=float, default=0.2,
                    help="IoU above which two rectangles are merged (default 0.2).")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    src = cv2.imread(a.crop)
    if src is None:
        raise SystemExit(f"crop not found: {a.crop}")
    with open(a.polys) as fh:
        pj = json.load(fh)
    with open(a.frame) as fh:
        fr = json.load(fh)

    W, H = int(fr["W"]), int(fr["H"])
    (e0, n0), (e1, n1) = fr["base_poly"]
    de, dn = e1 - e0, n1 - n0
    zmin, zmax = float(fr["zmin"]), float(fr["zmax"])
    dz = zmax - zmin

    # 1) replay crop_to_content
    if a.no_crop_content:
        x0, y0, x1, y1 = 0, 0, src.shape[1] - 1, src.shape[0] - 1
    else:
        x0, y0, x1, y1 = content_bbox(src)
    src_c = src[y0:y1 + 1, x0:x1 + 1]
    cw, ch = src_c.shape[1], src_c.shape[0]

    # 2) replay resize(W,H)
    fused = cv2.resize(src_c, (W, H), interpolation=cv2.INTER_AREA)

    # 3) replay deskew
    M = None
    if not a.no_deskew:
        M, _ = deskew_matrix(fused)
    fused_desk = cv2.warpPerspective(fused, M, (W, H)) if M is not None else fused

    sx, sy = W / cw, H / ch
    openings = []
    check = fused_desk.copy()
    # --- project each opening contour into normalised wall space (uf, zf) ---
    wins = []           # list of (N,2) arrays of [uf, zf] per opening
    for poly in pj["polys"]:
        pts = np.asarray(poly, np.float32)          # crop-pixel coords
        pts[:, 0] = (pts[:, 0] - x0) * sx           # -> resized frame
        pts[:, 1] = (pts[:, 1] - y0) * sy
        if M is not None:
            pts = cv2.perspectiveTransform(pts[None], M)[0]
        uf = np.clip(pts[:, 0] / W, 0.0, 1.0)
        zf = np.clip(1.0 - pts[:, 1] / H, 0.0, 1.0)
        wins.append(np.stack([uf, zf], 1))

    width_m = float(fr.get("width_m", dz))          # metres across the wall width

    # --- regularise to perfect (u,z) rectangles, optionally grid-snapped ---
    if a.regularize:
        # rect = [umin, umax, zmin_f, zmax_f] in normalised coords
        rects = np.array([[w[:, 0].min(), w[:, 0].max(),
                           w[:, 1].min(), w[:, 1].max()] for w in wins])
        min_u = a.min_wh_m / width_m
        min_z = a.min_wh_m / dz
        keep = (rects[:, 1] - rects[:, 0] >= min_u) & (rects[:, 3] - rects[:, 2] >= min_z)
        rects = rects[keep]
        if a.grid_snap and len(rects):
            tol_u, tol_z = a.snap_m / width_m, a.snap_m / dz
            rects[:, 0] = _snap1d(rects[:, 0], tol_u)   # left edges  (columns)
            rects[:, 1] = _snap1d(rects[:, 1], tol_u)   # right edges
            rects[:, 2] = _snap1d(rects[:, 2], tol_z)   # bottom edges (rows)
            rects[:, 3] = _snap1d(rects[:, 3], tol_z)   # top edges
        if len(rects) and not a.no_merge:
            n_before = len(rects)
            rects = _merge_overlaps(rects, a.merge_iou)
            if len(rects) != n_before:
                print(f"merged overlapping rectangles: {n_before} -> {len(rects)}")
        wins = [np.array([[u0, z0], [u1, z0], [u1, z1], [u0, z1]])
                for (u0, u1, z0, z1) in rects]

    # --- build 3D rings + UVs + the check overlay ---
    for w in wins:
        ring, uv = [], []
        for uf, zf in w:
            ring.append([e0 + uf * de, n0 + uf * dn, zmin + zf * dz])
            uv.append([float(uf), float(zf)])
        openings.append({"ring": ring, "uv": uv})
        ipts = np.round(np.stack([w[:, 0] * W, (1.0 - w[:, 1]) * H], 1)).astype(np.int32)
        cv2.polylines(check, [ipts], True, (0, 0, 255), 2)

    out_json = os.path.join(a.out, f"{fr['building_id']}_{fr['wall_name']}_openings.json")
    with open(out_json, "w") as fh:
        json.dump({
            "wall_name": fr["wall_name"], "class": a.cls,
            "base_poly": fr["base_poly"], "zmin": zmin, "zmax": zmax,
            "W": W, "H": H, "openings": openings,
        }, fh)
    cv2.imwrite(os.path.join(a.out, "openings_check.png"), check)
    print(f"projected {len(openings)} {a.cls} opening(s) onto wall '{fr['wall_name']}' "
          f"-> {os.path.basename(out_json)}")
    print(f"wrote openings_check.png ({W}x{H}) for visual alignment")


if __name__ == "__main__":
    main()

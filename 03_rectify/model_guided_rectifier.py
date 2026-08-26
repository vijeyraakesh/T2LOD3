"""
model_guided_rectifier.py  --  STEP (b): model-guided facade rectification

Produces ONE rectified, stitched (multi-camera median-fused), occlusion-reduced
facade image per building, ready for segmentation. This replaces the fragile
e2p + SIFT-stitch approach with 3D-model-guided inverse sampling.

Method (paper Sec. 3.2 + 3.5 PCA simplification, curved/unrolled variant):
  1. Extract the target building's main facade wall(s) from CityGML.
  2. Take the wall's BASE polyline as the horizontal (u) axis, arc-length
     parameterised -> curved facades "unroll" without stretching.
  3. Vertical (v) axis = wall base z -> top z.
  4. Build a dense 3D grid on this (curved) surface.
  5. For each camera panorama, VECTORISED inverse-project the whole grid into
     the equirect image and bilinear-sample. (Projection convention validated
     by calibrate_projection.py.)
  6. Per-camera facing/back-face culling: a camera only contributes to segments
     it actually faces.
  7. Median-fuse all camera layers -> transient occluders (van, lamppost, trees,
     people) vanish; the static wall survives.
  8. Emit the fused facade + a coverage mask (cells no camera saw).

Validated conventions (from calibrate_projection.py on MSH):
  * CRS EPSG:25832; camera lat/lng (WGS84) -> 25832.
  * pano.heading (deg) = centre-column bearing, CW from North; lon_sign=+1.
  * equirect: col = (az/360 + 0.5)*W ; row = (0.5 - elev/180)*H.
  * eye height ~2.5 m above wall base.
"""

import os
import math
import argparse
import xml.etree.ElementTree as ET

import numpy as np
import cv2
import pandas as pd
from pyproj import Transformer

NS = {
    'bldg': 'http://www.opengis.net/citygml/building/1.0',
    'gml':  'http://www.opengis.net/gml',
}
_TF = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)


# ==========================================================================
# CityGML wall extraction
# ==========================================================================
def load_walls(gml_path):
    """Return list of Nx3 arrays, one per WallSurface posList.

    Namespace-agnostic: matches by local tag name so it works for CityGML
    1.0 AND 2.0 (the bldg namespace URI differs between versions -- hardcoding
    building/1.0 silently found nothing on a 2.0 file)."""
    def ln(t):
        return t.split('}')[-1] if '}' in t else t
    root = ET.parse(gml_path).getroot()
    walls = []
    for w in root.iter():
        if ln(w.tag) != 'WallSurface':
            continue
        # first posList under this wall
        pl = None
        for e in w.iter():
            if ln(e.tag) == 'posList' and e.text:
                pl = e
                break
        if pl is None:
            continue
        v = list(map(float, pl.text.split()))
        pts = np.array([(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), 3)])
        if len(pts) >= 4:
            walls.append(pts)
    if not walls:
        raise ValueError("No WallSurface found.")
    return walls


def base_chain(wall_pts):
    """
    Extract the contiguous run of BASE (low-z) vertices as an ordered polyline.
    Returns Mx2 (E,N) base points ordered along the wall, plus (zmin, zmax).
    """
    z = wall_pts[:, 2]
    zmin, zmax = z.min(), z.max()
    zmid = (zmin + zmax) / 2.0
    is_base = z < zmid

    # find longest contiguous run of base vertices (ring may wrap)
    n = len(wall_pts)
    best_run = []
    i = 0
    # duplicate index space to handle wrap-around ring
    flags = list(is_base) + list(is_base)
    start = None
    runs = []
    for k in range(2 * n):
        if flags[k]:
            if start is None:
                start = k
        else:
            if start is not None:
                runs.append((start, k))
                start = None
    if start is not None:
        runs.append((start, 2 * n))
    if not runs:
        raise ValueError("No base vertices found.")
    s, e = max(runs, key=lambda r: r[1] - r[0])
    idx = [k % n for k in range(s, min(e, s + n))]
    base = wall_pts[idx][:, :2]

    # de-duplicate consecutive identical points
    dedup = [base[0]]
    for p in base[1:]:
        if np.hypot(*(p - dedup[-1])) > 1e-6:
            dedup.append(p)
    return np.array(dedup), zmin, zmax


def coverage_mask(grid_xyz, cam_xy, col_normals, max_grazing_deg):
    """
    The geometric validity mask sample_camera would produce for this camera --
    the per-column back-face / grazing cull -- WITHOUT touching pano pixels. Purely
    2D (matches sample_camera's cos_incidence, which uses only the horizontal ray),
    so it is exact for coverage and cheap enough to evaluate every wall x camera.
    """
    dx = grid_xyz[:, :, 0] - cam_xy[0]
    dy = grid_xyz[:, :, 1] - cam_xy[1]
    ray = np.stack([dx, dy], axis=-1)
    ray_n = ray / (np.linalg.norm(ray, axis=-1, keepdims=True) + 1e-9)
    ci = -(ray_n[:, :, 0] * col_normals[None, :, 0] +
           ray_n[:, :, 1] * col_normals[None, :, 1])
    return ci > math.cos(math.radians(max_grazing_deg))


def pick_facade_walls(walls, cam_xys, max_cam_dist=120.0, max_grazing=88.0,
                      margin_frac=1.0, min_width=5.0, coarse_px=4.0,
                      min_height=2.5):
    """
    Select the facade wall the cameras ACTUALLY OBSERVE BEST with a SINGLE view,
    not merely the widest -- so a courtyard/back wall the survey car never faced
    (the <50%-coverage / no-camera failure mode) can't win on width alone.

    For each candidate wall we build the SAME margined grid the rectifier will use
    (at a coarse px/m -- coverage is a fraction, scale-independent), then for every
    camera within max_cam_dist compute coverage_mask().mean(). The best single
    camera's coverage predicts the single-view rectification exactly.

    Wall score = best_single_cam_coverage * width * HEIGHT = the covered facade
    AREA (m^2). Height matters because LoD2 tags thin horizontal strips (floor-slab
    / parapet edges, ~0.2 m tall) that run the FULL facade width as WallSurface, so
    they are WIDER than any single tall bay; a coverage*width score picked such a
    band and the output collapsed to a ~14 px sliver. Multiplying by height makes a
    0.2 m band's area negligible vs the real facade, and also fixes short-wide base
    courses out-scoring the full facade. A hard min_height floor additionally drops
    the degenerate bands outright. Mirrors fuse_mode="single".
    """
    cam_xys = np.asarray(cam_xys, dtype=np.float64).reshape(-1, 2)

    scored = []          # (score, best_cov, width, base, zmin, zmax)
    for w in walls:
        base, zmin, zmax = base_chain(w)
        if len(base) < 2:
            continue
        width = np.hypot(*(base[-1] - base[0]))
        height = zmax - zmin
        if width < min_width or height < min_height:  # skip slivers / slab bands
            continue
        grid_xyz, (W, H), _ = build_facade_grid(base, zmin, zmax,
                                                px_per_m=coarse_px,
                                                margin_frac=margin_frac)
        c = base.mean(0)
        best_cov = 0.0
        for e, n in cam_xys:
            if np.hypot(e - c[0], n - c[1]) > max_cam_dist:
                continue
            coln = per_column_normals(base, W, np.array([e, n]))
            cov = float(coverage_mask(grid_xyz, (e, n), coln, max_grazing).mean())
            if cov > best_cov:
                best_cov = cov
        scored.append((best_cov * width * height, best_cov, width, base, zmin, zmax))

    if not scored:
        raise ValueError("No facade wall meets width/height threshold.")
    chosen = max(scored, key=lambda s: s[0])
    return (chosen[2], chosen[1], chosen[3], chosen[4], chosen[5])


# ==========================================================================
# Build the 3D curved-facade grid
# ==========================================================================
def build_facade_grid(base_poly, zmin, zmax, px_per_m=40.0, margin_frac=0.12,
                      margin_abs_x=0.0, margin_abs_z=0.0):
    """
    base_poly: Mx2 ordered (E,N) base points.
    margin_frac: fraction of wall size to pad on ALL FOUR sides so texture
      extraction has context (sky/ground/neighbor) instead of a hard edge-to-edge
      crop. Proportional -> works for any building size, city-wide. Set 0 for the
      exact-corner crop.
    margin_abs_x/z: ABSOLUTE minimum pad (metres) applied as a FLOOR on top of the
      proportional margin -- the effective pad is max(margin_frac*dim, margin_abs).
      A wrong/degenerate wall pick (e.g. a 0.2 m LoD2 slab band, or a genuinely
      short base course) has a tiny proportional margin, so the tile used to
      collapse to a ~14 px sliver that hid WHY the pick was bad. An absolute floor
      guarantees a full sky-to-ground scene is always rendered on the wall plane,
      so a bad pick / grazing camera is at least VISIBLE and diagnosable. Tall
      buildings are unaffected (their proportional margin already exceeds the floor).
    Returns:
      grid_xyz : (H, W, 3) world points on the wall plane (incl. margin)
      out_wh   : (W, H) output image size
      eff      : dict of EFFECTIVE bounds actually rasterized, so the GT frame
                 sidecar can match this tile exactly (u0,u1 along base; z0,z1).
    Horizontal axis = arc length along polyline (extended by margin);
    vertical = z (extended by margin). Top row = high z.
    """
    seg = np.diff(base_poly, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0], np.cumsum(seglen)])
    total_len = cum[-1]
    height_m = zmax - zmin

    # --- proportional margin on all four sides ---
    # proportional pad, floored by an absolute minimum (metres) so a degenerate
    # short/thin wall pick can't collapse the tile below a full-scene view
    mx = max(margin_frac * total_len, margin_abs_x)   # horizontal pad (m arc len)
    mz = max(margin_frac * height_m, margin_abs_z)    # vertical pad (m of z)
    u0, u1 = -mx, total_len + mx        # extended arc-length range
    z0, z1 = zmin - mz, zmax + mz       # extended z range

    W = max(int((u1 - u0) * px_per_m), 2)
    H = max(int((z1 - z0) * px_per_m), 2)

    # arc-length position for each column (may go negative / past total_len);
    # np.interp CLAMPS outside [0,total_len], so margin columns extrapolate along
    # the END TANGENT of the base polyline (straight continuation of the wall).
    u_positions = np.linspace(u0, u1, W)
    E = np.interp(u_positions, cum, base_poly[:, 0])
    N = np.interp(u_positions, cum, base_poly[:, 1])
    # extend past the ends along the wall tangent instead of clamping flat
    if total_len > 1e-6:
        d0 = (base_poly[1] - base_poly[0]); d0 /= (np.hypot(*d0) + 1e-9)
        d1 = (base_poly[-1] - base_poly[-2]); d1 /= (np.hypot(*d1) + 1e-9)
        left = u_positions < 0
        right = u_positions > total_len
        E[left] = base_poly[0, 0] + u_positions[left] * d0[0]
        N[left] = base_poly[0, 1] + u_positions[left] * d0[1]
        E[right] = base_poly[-1, 0] + (u_positions[right] - total_len) * d1[0]
        N[right] = base_poly[-1, 1] + (u_positions[right] - total_len) * d1[1]

    zs = np.linspace(z1, z0, H)         # top row = high z (incl. sky margin)

    grid_xyz = np.empty((H, W, 3), dtype=np.float64)
    grid_xyz[:, :, 0] = E[None, :]
    grid_xyz[:, :, 1] = N[None, :]
    grid_xyz[:, :, 2] = zs[:, None]
    eff = dict(u0=float(u0), u1=float(u1), z0=float(z0), z1=float(z1),
               total_len=float(total_len), margin_frac=float(margin_frac),
               margin_abs_x=float(margin_abs_x), margin_abs_z=float(margin_abs_z))
    return grid_xyz, (W, H), eff


def per_column_normals(base_poly, W, cam_xy):
    """
    Outward unit normal for every output column (W of them), computed from the
    LOCAL polyline segment at that column's arc-length position, oriented toward
    the camera side. Returns (W,2). This is the curved-facade-correct version.
    """
    seg = np.diff(base_poly, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0], np.cumsum(seglen)])
    total = cum[-1]
    u_positions = np.linspace(0, total, W)

    # which segment each column falls in
    seg_idx = np.clip(np.searchsorted(cum, u_positions, side='right') - 1,
                      0, len(seg) - 1)
    d = seg[seg_idx]                                  # (W,2) local direction
    L = np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9
    nrm = np.stack([-d[:, 1], d[:, 0]], axis=-1) / L  # (W,2) left normal

    # orient each toward camera
    c = base_poly.mean(0)
    flip = ((cam_xy[0] - c[0]) * nrm[:, 0] +
            (cam_xy[1] - c[1]) * nrm[:, 1]) < 0
    nrm[flip] *= -1
    return nrm                                        # (W,2)


# ==========================================================================
# Vectorised inverse projection + sampling
# ==========================================================================
def sample_camera(grid_xyz, cam_xyz, heading_deg, pano_img, col_normals,
                  lon_sign=+1.0, max_grazing_deg=60.0):
    """
    Project the whole grid into this camera's panorama and bilinear-sample.
    col_normals : (W,2) per-column outward wall normals.
    Returns (layer BGR HxWx3 uint8, valid mask HxW bool).
    Culls cells the camera views too grazingly or from behind (per-column).
    """
    H, W, _ = grid_xyz.shape
    img_h, img_w = pano_img.shape[:2]

    dx = grid_xyz[:, :, 0] - cam_xyz[0]
    dy = grid_xyz[:, :, 1] - cam_xyz[1]
    dz = grid_xyz[:, :, 2] - cam_xyz[2]

    bearing = np.degrees(np.arctan2(dx, dy))          # CW from North
    az = ((bearing - heading_deg + 180.0) % 360.0) - 180.0
    horiz = np.hypot(dx, dy)
    elev = np.degrees(np.arctan2(dz, horiz))

    col = ((az * lon_sign) / 360.0 + 0.5) * img_w
    row = (0.5 - elev / 180.0) * img_h

    # per-column back-face / grazing cull
    ray = np.stack([dx, dy], axis=-1)
    ray_n = ray / (np.linalg.norm(ray, axis=-1, keepdims=True) + 1e-9)
    # col_normals is (W,2) -> broadcast over rows
    nx = col_normals[None, :, 0]
    ny = col_normals[None, :, 1]
    cos_incidence = -(ray_n[:, :, 0] * nx + ray_n[:, :, 1] * ny)
    valid = cos_incidence > math.cos(math.radians(max_grazing_deg))

    # bilinear sample (with horizontal wrap)
    col_w = np.mod(col, img_w)
    x0 = np.floor(col_w).astype(np.int64) % img_w
    x1 = (x0 + 1) % img_w
    y0 = np.clip(np.floor(row).astype(np.int64), 0, img_h - 1)
    y1 = np.clip(y0 + 1, 0, img_h - 1)
    wx = (col_w - np.floor(col_w))[..., None]
    wy = (row - np.floor(row))[..., None]

    in_row = (row >= 0) & (row < img_h)
    valid &= in_row

    p00 = pano_img[y0, x0].astype(np.float32)
    p01 = pano_img[y0, x1].astype(np.float32)
    p10 = pano_img[y1, x0].astype(np.float32)
    p11 = pano_img[y1, x1].astype(np.float32)
    top = p00 * (1 - wx) + p01 * wx
    bot = p10 * (1 - wx) + p11 * wx
    layer = (top * (1 - wy) + bot * wy)
    layer[~valid] = 0

    # per-pixel quality = FRONTALITY (cos_incidence: 1 head-on, 0 edge-on). NOT
    # divided by distance: the old cos/dist blew up for a very close camera, so a
    # tiny sharp sliver outscored a full frontal view. Summed over covered pixels
    # this becomes "frontal coverage", which penalises BOTH a few-pixel sliver and
    # a grazing edge-on smear (many pixels but tiny cos) -> picks the most head-on,
    # widest single view.
    quality = np.where(valid, np.clip(cos_incidence, 0.0, None), 0.0)
    return layer.astype(np.uint8), valid, quality


def median_fuse(layers, masks):
    """Plain median across valid layers (legacy). Kept for comparison."""
    stack = np.stack(layers, axis=0).astype(np.float32)
    mstack = np.stack(masks, axis=0)
    stack[~mstack] = np.nan
    with np.errstate(all='ignore'):
        fused = np.nanmedian(stack, axis=0)
    coverage = mstack.any(axis=0)
    fused = np.nan_to_num(fused).astype(np.uint8)
    fused[~coverage] = 0
    return fused, coverage


def quality_fuse(layers, masks, qualities, top_k=3, smooth_px=151, feather=True):
    """
    Spatially-coherent fusion.

    The per-pixel 'quality' (cos_incidence / distance) is smoothed HORIZONTALLY
    so the best-camera assignment changes gradually across the facade (one soft
    transition) instead of flickering column-to-column (which causes seams).

    top_k=1  -> per pixel take the single best (smoothed) camera, but blend
                across transitions via a weighted average of the top-2 so the
                seam between left- and right-perspective cameras is feathered.
    top_k>1  -> median of the top-k after smoothing (more occlusion robustness).
    """
    L = np.stack(layers, axis=0).astype(np.float32)    # K,H,W,3
    M = np.stack(masks, axis=0)                         # K,H,W
    Q = np.stack(qualities, axis=0).astype(np.float32)  # K,H,W
    K, H, W = M.shape

    # horizontal smoothing of each camera's quality (odd kernel width)
    if smooth_px and smooth_px >= 3:
        k = smooth_px if smooth_px % 2 == 1 else smooth_px + 1
        ker = np.ones((1, k), np.float32) / k
        for i in range(K):
            Q[i] = cv2.filter2D(Q[i], -1, ker, borderType=cv2.BORDER_REPLICATE)
    Q[~M] = -1.0
    coverage = M.any(axis=0)

    if top_k <= 1 and feather:
        # weighted blend of the TOP-2 cameras by smoothed quality -> feathered seam
        order = np.argsort(-Q, axis=0)                 # K,H,W best first
        ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        i0 = order[0]; i1 = order[1] if K > 1 else order[0]
        q0 = np.clip(Q[i0, ii, jj], 0, None)
        q1 = np.clip(Q[i1, ii, jj], 0, None)
        v0 = M[i0, ii, jj]; v1 = M[i1, ii, jj]
        c0 = L[i0, ii, jj]; c1 = L[i1, ii, jj]          # H,W,3
        w0 = np.where(v0, q0, 0.0)[..., None]
        w1 = np.where(v1, q1, 0.0)[..., None]
        wsum = w0 + w1
        fused = np.where(wsum > 0, (c0 * w0 + c1 * w1) / (wsum + 1e-9), 0.0)
    else:
        # median of top-k after smoothing
        order = np.argsort(-Q, axis=0)
        keep = np.zeros_like(M)
        ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        for r in range(min(max(top_k, 1), K)):
            idx = order[r]
            keep[idx, ii, jj] |= M[idx, ii, jj]
        Lm = L.copy()
        Lm[~keep] = np.nan
        with np.errstate(all='ignore'):
            fused = np.nanmedian(Lm, axis=0)

    fused = np.nan_to_num(fused).astype(np.uint8)
    fused[~coverage] = 0
    return fused, coverage


# ==========================================================================
# Mosaic fusion (parallax-robust)
# ==========================================================================
# Why this exists:
#   quality_fuse/median_fuse BLEND multiple cameras per pixel. The facade grid
#   is a flat PLANE, but real facades have depth (recesses, cantilevers, glass
#   reflections). Features off the plane project to DIFFERENT pixels in each
#   camera, so any per-pixel blend of >1 camera DOUBLES them (the "MSH"/"DAT 3"
#   ghosting). Exposure differences between cameras add vertical tonal bands.
#
#   mosaic_fuse avoids blending: every output pixel is taken from EXACTLY ONE
#   camera (single-source -> no doubling), the label field is spatially smooth
#   (few, well-placed seams), cameras are exposure-equalised first (no bands),
#   and other cameras are pulled in only to PATCH the reference where it is
#   occluded (trees/poles/people) or has no coverage. When one camera already
#   sees the whole facade cleanly (common), the labels collapse to it and the
#   result is that one clean view -- never worse than single-best-camera.

def compensate_exposure(L, M, med):
    """Per-camera, per-channel gain that matches each layer's mean (over its own
    valid pixels) to the median image's mean there. Removes the tonal banding
    between cameras. L is modified in place (float32 K,H,W,3)."""
    K = L.shape[0]
    for k in range(K):
        m = M[k]
        if m.sum() < 50:
            continue
        for c in range(3):
            b = float(L[k, ..., c][m].mean())
            a = float(med[..., c][m].mean())
            if b > 1e-3:
                L[k, ..., c] *= np.clip(a / b, 0.6, 1.8)
    return L


def mosaic_fuse(layers, masks, quals, occ_weight=4.0, coherence_px=121,
                feather_px=25, ref_bias=0.3, exposure=True,
                facade_tau=28.0, min_consensus=2):
    """
    Parallax-robust fusion by discrete single-source labelling.

    layers/masks/quals : lists of K arrays (HxWx3 uint8, HxW bool, HxW float).
    occ_weight   : how strongly to avoid pixels that show a transient occluder
                   (tree/car/pole). Occlusion is CONSENSUS-GATED (below) so this
                   does NOT fight view-dependent glass reflections.
    coherence_px : Gaussian width used to smooth the per-camera cost so labels
                   form large coherent regions with few seams (approximates the
                   graph-cut smoothness term without the dependency).
    feather_px   : width of the ONLY place blending happens -- a thin band at
                   label boundaries, so seams are invisible but interiors stay
                   single-source (no ghosting).
    ref_bias     : cost bonus for the globally-best camera so it wins ties ->
                   fewer seams; degrades gracefully to ~single clean camera.
    facade_tau   : colour distance (0..441) within which two cameras are deemed
                   to agree on the facade at a pixel.
    min_consensus: how many cameras must agree before a deviating camera is
                   treated as an occluder. >=2 means a lone reflection (all
                   cameras disagree) is NEVER mistaken for an occluder, so clean
                   frontal glass is kept instead of swapped for an oblique view.

    Returns (fused BGR uint8, coverage bool).
    """
    L = np.stack(layers, axis=0).astype(np.float32)     # K,H,W,3
    M = np.stack(masks, axis=0)                          # K,H,W
    Q = np.stack(quals, axis=0).astype(np.float32)      # K,H,W
    K, H, W = M.shape
    coverage = M.any(axis=0)

    # --- robust facade estimate (occluders differ per camera -> median is wall)
    Lm = L.copy()
    Lm[~M] = np.nan
    with np.errstate(all='ignore'):
        med = np.nanmedian(Lm, axis=0)                  # H,W,3
    med = np.nan_to_num(med)

    if exposure:
        compensate_exposure(L, M, med)

    # --- GLOBAL quality normalisation (percentiles over ALL cameras' valid
    # pixels) so a close/frontal camera genuinely outscores a far/oblique one.
    # Per-camera normalisation would flatten this and let oblique views win.
    allq = Q[M]
    glo, ghi = np.percentile(allq, 5), np.percentile(allq, 99)
    Qn = np.clip((Q - glo) / (ghi - glo + 1e-9), 0.0, 1.0)
    Qn[~M] = 0.0

    # --- consensus facade colour + agreement count (occluder discrimination).
    # A real occluder: the culprit camera deviates from the facade WHILE several
    # other cameras agree on it. A glass reflection: every camera differs, so no
    # consensus forms and no occluder penalty is applied (quality alone decides).
    diff = np.linalg.norm(L - med[None], axis=-1)       # K,H,W  dist to median
    agree = (diff < facade_tau) & M                     # K,H,W
    n_agree = agree.sum(axis=0)                          # H,W
    consensus = n_agree >= min_consensus                # H,W
    denom = np.maximum(n_agree, 1)[..., None]
    cons = np.where((n_agree > 0)[..., None],
                    (L * agree[..., None]).sum(axis=0) / denom, med)  # H,W,3
    occ = np.zeros((K, H, W), np.float32)
    occ[:] = np.linalg.norm(L - cons[None], axis=-1) / 441.67
    occ[:, ~consensus] = 0.0                             # no consensus -> no penalty
    occ[~M] = 0.0

    HUGE = 1e9

    # --- REFERENCE ANCHORING. When one camera already sees (nearly) the whole
    # facade, splitting the tile across many comparably-good cameras creates
    # many seams, and every seam feather-blends two parallax-shifted views ->
    # local melting. So we anchor to the single best camera: it pays ONLY its
    # occluder cost (its quality variations no longer create seams) minus a
    # pull, so it wins everywhere EXCEPT where it is invalid or genuinely
    # occluded. Other cameras are then used only to patch those few spots.
    cam_score = [float(np.where(M[k], np.clip(Q[k], 0, None), 0).sum())
                 for k in range(K)]
    best_cam = int(np.argmax(cam_score))

    cost = (1.0 - Qn) + occ_weight * occ                 # K,H,W (lower = better)
    cost[best_cam] = occ_weight * occ[best_cam] - ref_bias  # anchor: no quality term

    # --- SAFE PATCHING: a non-reference camera is ELIGIBLE only where it is a
    # facade INLIER (agrees with the consensus colour). Where no camera agrees
    # -- sky clouds that differ by capture date, or view-dependent glass
    # reflections -- every alternative is ineligible and the reference is kept,
    # so patching can only ever improve a pixel, never swap in a mismatched
    # sky/reflection blob. The reference is eligible wherever it is valid.
    inlier = (np.linalg.norm(L - cons[None], axis=-1) < facade_tau) & M
    elig = inlier.copy()
    elig[best_cam] = M[best_cam]

    # --- spatial smoothing -> coherent label regions, few seams. MASK-AWARE
    # (normalised convolution): only eligible pixels contribute, so the large
    # ineligible/invalid cost never bleeds into eligible neighbours near a
    # coverage or seam edge (a plain blur of a 1e9 sentinel would corrupt them).
    if coherence_px and coherence_px >= 3:
        ks = coherence_px | 1
        w = elig.astype(np.float32)
        for k in range(K):
            num = cv2.GaussianBlur(cost[k] * w[k], (ks, ks), 0)
            den = cv2.GaussianBlur(w[k], (ks, ks), 0)
            ok = den > 1e-6
            cost[k] = np.where(ok, num / np.where(ok, den, 1.0), HUGE)

    D = cost
    D[~elig] = HUGE                                      # ineligible -> hard off

    label = np.argmin(D, axis=0)                         # H,W
    label[~coverage] = best_cam

    # --- feathered single-source compositing: weight is 1 inside each label
    # region, blurred only near boundaries, zeroed where a camera is invalid.
    Wt = np.zeros((K, H, W), np.float32)
    for k in range(K):
        Wt[k] = (label == k).astype(np.float32)
    if feather_px and feather_px >= 3:
        kf = feather_px | 1
        for k in range(K):
            Wt[k] = cv2.GaussianBlur(Wt[k], (kf, kf), 0)
    Wt[~M] = 0.0
    wsum = Wt.sum(axis=0) + 1e-9
    fused = (L * Wt[..., None]).sum(axis=0) / wsum[..., None]

    fused = np.clip(fused, 0, 255).astype(np.uint8)
    fused[~coverage] = 0

    # diagnostics: how many pixels each camera won
    used = np.bincount(label[coverage].ravel(), minlength=K)
    frac = used / max(1, coverage.sum())
    print("  mosaic labels (share of facade): " + ", ".join(
        f"cam{ k }={f*100:.0f}%" for k, f in enumerate(frac) if f > 0.005))
    return fused, coverage


# ==========================================================================
# Main
# ==========================================================================
def run(gml_path, pano_dir, meta_csv, building_id, out_dir,
        lon_sign=+1.0, eye_height=2.5, px_per_m=40.0, debug_layers=True,
        max_cam_dist=55.0, top_k=1, smooth_px=151, feather=True,
        margin_frac=0.12, single_cam=False, fuse_mode="single",
        occ_weight=4.0, coherence_px=121, feather_px=25, max_grazing=60.0,
        margin_abs=0.0):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(meta_csv)

    # Which cameras see this building? Use geofov CSV if the caller passed the
    # geofov file; here we accept any metadata with pid,lat,lng,heading/degree.
    rows = df.to_dict('records')

    walls = load_walls(gml_path)

    # Choose the facade wall the cameras actually OBSERVE (max covered length),
    # using the full camera set + the same distance/grazing gates as sampling, so
    # a courtyard/back wall the survey car never faced can't win on width alone.
    cam_xys = np.array([_TF.transform(float(r['lng']), float(r['lat']))
                        for r in rows])
    width, cov_frac, base_poly, zmin, zmax = pick_facade_walls(
        walls, cam_xys, max_cam_dist=max_cam_dist, max_grazing=max_grazing,
        margin_frac=margin_frac)
    print(f"Facade wall: width={width:.1f}m predicted_cov={cov_frac:.0%} "
          f"z=[{zmin:.1f},{zmax:.1f}] base_pts={len(base_poly)}")

    grid_xyz, (W, H), eff = build_facade_grid(base_poly, zmin, zmax, px_per_m,
                                              margin_frac=margin_frac,
                                              margin_abs_x=margin_abs,
                                              margin_abs_z=margin_abs)
    print(f"Facade grid: {W} x {H} px ({px_per_m:.0f} px/m, "
          f"margin={margin_frac:.0%} floor={margin_abs:.0f}m)")

    facade_centroid = base_poly.mean(0)

    layers, masks, quals, kept_pids = [], [], [], []
    for rec in rows:
        pid = str(rec['pid'])
        pano_path = os.path.join(pano_dir, f"{pid}.jpg")
        pano = cv2.imread(pano_path)
        if pano is None:
            print(f"  skip {pid}: panorama not found")
            continue
        ce, cn = _TF.transform(float(rec['lng']), float(rec['lat']))

        # --- distance pre-filter: drop far cameras before sampling ---
        cam_dist = np.hypot(ce - facade_centroid[0], cn - facade_centroid[1])
        if cam_dist > max_cam_dist:
            print(f"  {pid}: dist {cam_dist:.0f}m > {max_cam_dist:.0f}m -> skip (too far)")
            continue

        cam_xyz = (ce, cn, zmin + eye_height)
        heading = float(rec['degree']) if not pd.isna(rec.get('degree')) \
            else math.degrees(float(rec['heading']))
        col_normals = per_column_normals(base_poly, W, np.array([ce, cn]))
        layer, mask, quality = sample_camera(grid_xyz, cam_xyz, heading, pano,
                                             col_normals, lon_sign=lon_sign,
                                             max_grazing_deg=max_grazing)
        cov = 100.0 * mask.mean()
        print(f"  {pid}: dist {cam_dist:4.0f}m  coverage {cov:5.1f}%")
        if mask.sum() == 0:
            continue
        layers.append(layer)
        masks.append(mask)
        quals.append(quality)
        kept_pids.append(pid)
        if debug_layers:
            dbg = layer.copy()
            dbg[~mask] = (40, 40, 40)
            cv2.imwrite(os.path.join(out_dir, f"layer_{pid}.jpg"), dbg)

    if not layers:
        print("No usable camera layers. Aborting.")
        return

    # single_cam flag is legacy shorthand for fuse_mode="single"
    if single_cam:
        fuse_mode = "single"

    if fuse_mode == "single":
        # Whole-tile single-best-camera: no per-pixel fusion, so there are NO
        # seams to misalign under parallax. Pick the camera with the highest
        # FRONTAL COVERAGE = sum of cos_incidence over its covered pixels (quality
        # is now cos_incidence, see sample_camera). This balances the two failure
        # modes: a close few-pixel sliver has too few pixels, a grazing edge-on
        # smear has tiny per-pixel cos -> the most head-on, widest view wins.
        scores = [float(np.where(m, np.clip(q, 0, None), 0.0).sum())
                  for m, q in zip(masks, quals)]
        best = int(np.argmax(scores))
        best_pid = kept_pids[best]
        print(f"\nSingle-camera mode: {len(layers)} candidates, best = {best_pid} "
              f"(coverage {100.0*masks[best].mean():.1f}%, frontal-score {scores[best]:.0f})")
        fused = layers[best].copy()
        coverage = masks[best]
        fused[~coverage] = 0
    elif fuse_mode == "mosaic":
        # Parallax-robust: discrete single-source labelling + occluder patching.
        print(f"\nMosaic fusion over {len(layers)} cameras "
              f"(occ_weight={occ_weight}, coherence={coherence_px}px, "
              f"feather={feather_px}px)")
        fused, coverage = mosaic_fuse(layers, masks, quals,
                                      occ_weight=occ_weight,
                                      coherence_px=coherence_px,
                                      feather_px=feather_px)
    elif fuse_mode == "median":
        fused, coverage = median_fuse(layers, masks)
    else:  # "feather" -- legacy per-pixel quality blend (causes ghosting)
        fused, coverage = quality_fuse(layers, masks, quals, top_k=top_k,
                                       smooth_px=smooth_px, feather=feather)
    out_face = os.path.join(out_dir, f"{building_id}_facade_rectified.jpg")
    out_cov = os.path.join(out_dir, f"{building_id}_coverage_mask.png")
    cv2.imwrite(out_face, fused)
    cv2.imwrite(out_cov, (coverage * 255).astype(np.uint8))
    print(f"\nSaved rectified facade -> {out_face}")
    print(f"Saved coverage mask   -> {out_cov}")
    print(f"Overall coverage: {100.0*coverage.mean():.1f}% of facade grid")

    # Frame sidecar: EXACT bounds (incl. margin) this tile used, so the GT
    # generator (--frame-json) rasterizes into identical pixels. Without this,
    # adding margin would desync GT from the tile.
    import json as _json
    frame_meta = {
        "building_id": building_id,
        "base_poly": np.asarray(base_poly).tolist(),
        "zmin": float(zmin), "zmax": float(zmax),
        "px_per_m": float(px_per_m), "W": int(W), "H": int(H),
        "margin_frac": float(margin_frac), "margin_abs": float(margin_abs),
        "u0": eff["u0"], "u1": eff["u1"], "z0": eff["z0"], "z1": eff["z1"],
        "total_len": eff["total_len"],
    }
    with open(os.path.join(out_dir, f"{building_id}_frame.json"), "w") as _fh:
        _json.dump(frame_meta, _fh, indent=2)
    print(f"Saved frame sidecar   -> {building_id}_frame.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--gml', required=True)
    ap.add_argument('--pano_dir', required=True,
                    help="folder containing {pid}.jpg panoramas")
    ap.add_argument('--meta', required=True,
                    help="CSV with pid,lat,lng,heading,degree for cameras of this building")
    ap.add_argument('--building_id', required=True)
    ap.add_argument('--out', default="facade_out")
    ap.add_argument('--lon_sign', type=float, default=1.0)
    ap.add_argument('--eye_height', type=float, default=2.5)
    ap.add_argument('--px_per_m', type=float, default=40.0)
    ap.add_argument('--max_cam_dist', type=float, default=55.0,
                    help="drop cameras farther than this (m) from facade centroid")
    ap.add_argument('--top_k', type=int, default=1,
                    help="per pixel: 1 = feathered best-camera (sharp), >1 = median of top-k (occlusion-robust)")
    ap.add_argument('--smooth_px', type=int, default=151,
                    help="horizontal smoothing of quality maps (px) for seam-free camera selection")
    ap.add_argument('--no_feather', action='store_true',
                    help="disable top-2 feather blending at transitions")
    ap.add_argument('--no_debug', action='store_true')
    ap.add_argument('--margin_frac', type=float, default=0.12,
                    help='proportional context margin on all 4 sides (0=exact crop)')
    ap.add_argument('--margin_abs', type=float, default=20.0,
                    help='ABSOLUTE minimum context margin (m) on all 4 sides, as a '
                         'floor on top of --margin_frac. Guarantees a full '
                         'sky-to-ground scene even when the wall pick is short/thin '
                         '(so bad picks are visible, not collapsed to a sliver). '
                         'Tall buildings unaffected. Set 0 for pure proportional.')
    ap.add_argument('--single_cam', action='store_true',
                    help='whole-tile single-best-camera (no per-pixel fusion); '
                         'seam-free under parallax. Best for evaluation tiles.')
    ap.add_argument('--fuse_mode', default='single',
                    choices=['single', 'mosaic', 'median', 'feather'],
                    help='single (default): one best-view camera, seam-free '
                         '(recommended -- stitching ghosts on deep/glass '
                         'facades). mosaic: parallax-robust single-source '
                         'labelling + occluder patching. median: legacy '
                         'nanmedian. feather: legacy per-pixel blend (ghosts).')
    ap.add_argument('--occ_weight', type=float, default=4.0,
                    help='mosaic: strength of occluder avoidance. Consensus-'
                         'gated, so it targets real occluders (trees/cars/'
                         'poles), not view-dependent glass reflections.')
    ap.add_argument('--coherence_px', type=int, default=121,
                    help='mosaic: label-smoothing width; larger = fewer, '
                         'larger single-camera regions (fewer seams).')
    ap.add_argument('--max_grazing', type=float, default=60.0,
                    help='cull cells viewed more grazing than this (deg). '
                         'Raise toward ~89 for a complete, unclipped wide view '
                         '(far cells get stretched but nothing is left black).')
    ap.add_argument('--feather_px', type=int, default=25,
                    help='mosaic: seam blend width (the ONLY place blending '
                         'happens). Keep small to avoid re-introducing ghosting.')
    args = ap.parse_args()

    run(args.gml, args.pano_dir, args.meta, args.building_id, args.out,
        lon_sign=args.lon_sign, eye_height=args.eye_height,
        px_per_m=args.px_per_m, debug_layers=not args.no_debug,
        max_cam_dist=args.max_cam_dist, top_k=args.top_k,
        smooth_px=args.smooth_px, feather=not args.no_feather,
        margin_frac=args.margin_frac, single_cam=args.single_cam,
        fuse_mode=args.fuse_mode, occ_weight=args.occ_weight,
        coherence_px=args.coherence_px, feather_px=args.feather_px,
        max_grazing=args.max_grazing, margin_abs=args.margin_abs)
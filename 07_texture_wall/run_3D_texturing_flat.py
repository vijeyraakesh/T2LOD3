"""
run_3D_texturing_flat.py -- Stage 06, FLATTEN-THEN-RECTIFY variant.

For each CAMERA-VISIBLE wall of the building:
  1. cluster the WallSurface faces into walls by outward-normal bearing;
  2. keep only walls the cameras actually see (facing test);
  3. flatten each visible wall onto its DOMINANT (largest-area) plane, which for
     MSH is also the front-most plane -> the cantilever/notch/recess collapses in,
     giving a clean planar WallSurface suitable for CityGML (no protrusion);
  4. derive that plane's base polyline (bottom edge, full wall width) + z-range;
  5. call the VALIDATED rectifier (build_facade_grid -> sample_camera ->
     quality_fuse) restricted to the cameras that see the wall, producing one
     rectified image per wall (straight verticals, multi-camera fused);
  6. emit ONE OBJ: one flat quad per visible wall (planar UVs onto its rectified
     image) + the untextured remainder in object 'default' (true geometry kept).

Reuses model_guided_rectifier.py wholesale -- no validated code is rewritten.
A flat wall is just the degenerate (single-segment) case of the rectifier's
curved-facade grid, so the flat base polyline plugs straight in.
"""

import os
import sys
import math
import argparse

import numpy as np
import cv2

# model_guided_rectifier lives in 03_rectify/ (sibling stage). Add it to the path
# so this texturer can reuse its validated projection + fusion helpers.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "03_rectify"))
import model_guided_rectifier as mgr   # reuse validated projection + fusion


# ---------------------------------------------------------------------------
# OBJ loading (robust: CRLF, f a/b/c, quad fan-triangulation)
# ---------------------------------------------------------------------------
def load_obj(path):
    verts, faces = [], []
    with open(path, "r", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln.startswith("v "):
                p = ln.split()
                if len(p) >= 4:
                    verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif ln.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in ln.split()[1:] if t]
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    V = np.asarray(verts, float)
    F = np.asarray(faces, int)
    return V, F


# ---------------------------------------------------------------------------
# Wall clustering + visibility
# ---------------------------------------------------------------------------
def outward_normals(V, F, center):
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    tc = (p0 + p1 + p2) / 3.0
    flip = np.einsum("ij,ij->i", nrm, tc - center) < 0
    nrm[flip] *= -1.0
    L = np.linalg.norm(nrm, axis=1)
    good = L > 1e-9
    unit = np.zeros_like(nrm)
    unit[good] = nrm[good] / L[good, None]
    area = L / 2.0
    return unit, area, tc, good


def wall_bearing_groups(unit, good, bin_deg=90.0, min_horiz=0.3):
    h = unit[:, :2]
    Lh = np.linalg.norm(h, axis=1)
    wall = good & (Lh > min_horiz)
    bearing = (np.degrees(np.arctan2(h[:, 0], h[:, 1])) % 360)
    grp = np.where(wall, (np.round(bearing / bin_deg) * bin_deg) % 360, -1).astype(int)
    return grp


def camera_positions(meta_csv):
    import pandas as pd
    df = pd.read_csv(meta_csv)
    cams = []
    for r in df.to_dict("records"):
        e, n = mgr._TF.transform(float(r["lng"]), float(r["lat"]))
        heading = float(r["degree"]) if not pd.isna(r.get("degree")) \
            else math.degrees(float(r["heading"]))
        cams.append({"pid": str(r["pid"]), "E": e, "N": n, "heading": heading})
    return cams


def wall_is_visible(V, F, grp, g, cams, center, cam_z, max_grazing=75.0):
    """True if any camera usably faces this wall group; also returns the
    subset of camera pids that see it (facing score > 0)."""
    m = grp == g
    p0, p1, p2 = V[F[m][:, 0]], V[F[m][:, 1]], V[F[m][:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    tc = (p0 + p1 + p2) / 3.0
    flip = np.einsum("ij,ij->i", nrm, tc - center) < 0
    nrm[flip] *= -1.0
    Ln = np.linalg.norm(nrm, axis=1)
    ok = Ln > 1e-9
    unit = np.zeros_like(nrm); unit[ok] = nrm[ok] / Ln[ok, None]
    cos_max = math.cos(math.radians(max_grazing))

    seeing = []
    for c in cams:
        cam = np.array([c["E"], c["N"], cam_z])
        ray = tc - cam
        d = np.linalg.norm(ray, axis=1)
        good = d > 1e-6
        cosi = np.full(len(tc), -1.0)
        cosi[good] = -np.einsum("ij,ij->i", ray[good] / d[good, None], unit[good])
        if np.any((cosi > cos_max) & ok):
            seeing.append(c["pid"])
    return len(seeing) > 0, seeing


# ---------------------------------------------------------------------------
# Flatten a wall to its dominant plane -> base polyline + z-range
# ---------------------------------------------------------------------------
def dominant_plane_base(V, F, area, unit, grp, g, gap=0.8):
    """
    Cluster the wall's faces by depth (offset along mean outward normal);
    pick the largest-area cluster (dominant plane, = front-most for MSH).
    Return a 2-point base polyline (E,N) spanning the FULL wall width at that
    plane, its zmin/zmax (full wall height), and the plane outward normal.
    """
    m = grp == g
    faces = F[m]
    fa = area[m]
    mean_n = unit[m].mean(0); mean_n /= (np.linalg.norm(mean_n) + 1e-12)
    tc = (V[faces[:, 0]] + V[faces[:, 1]] + V[faces[:, 2]]) / 3.0
    depth = tc @ mean_n

    order = np.argsort(depth)
    d_sorted = depth[order]
    lab_sorted = np.zeros(len(d_sorted), int)
    cl = 0
    for i in range(1, len(d_sorted)):
        if d_sorted[i] - d_sorted[i - 1] > gap:
            cl += 1
        lab_sorted[i] = cl
    labels = np.empty(len(depth), int)
    labels[order] = lab_sorted
    ncl = labels.max() + 1
    areas = np.array([fa[labels == c].sum() for c in range(ncl)])
    dom = int(np.argmax(areas))

    # Vertices of the DOMINANT PLANE only (not the whole wall group). Using the
    # full group's z-range over-sizes the quad when the wall has taller triangles
    # that belong to a different plane (e.g. MSH south wall: full 35.7 m vs
    # dominant plane 32.2 m) -> the textured quad would stick up above the roof.
    dom_faces = faces[labels == dom]
    dom_vidx = np.unique(dom_faces.reshape(-1))
    dom_v = V[dom_vidx]
    zmin, zmax = float(dom_v[:, 2].min()), float(dom_v[:, 2].max())

    # dominant plane offset (mean depth of that cluster) along mean_n
    dom_depth = float(depth[labels == dom].mean())

    # In-plane horizontal direction. The base polyline must run so the wall,
    # viewed from OUTSIDE (the camera side), reads left->right un-mirrored --
    # i.e. cross(outward_normal, base_dir) points UP (+Z), right-handed. That is
    # base_dir = cross(+Z, outward_normal) = [-n_y, n_x]. Using the opposite sign
    # mirrors the rectified image (the "MSH" sign came out reversed).
    horiz_dir = np.array([-mean_n[1], mean_n[0]])          # perp to normal, in XY
    horiz_dir /= (np.linalg.norm(horiz_dir) + 1e-12)

    s = dom_v[:, :2] @ horiz_dir
    i_lo, i_hi = int(np.argmin(s)), int(np.argmax(s))

    def to_plane(xy):
        cur = xy[0] * mean_n[0] + xy[1] * mean_n[1]
        return np.array([xy[0] + (dom_depth - cur) * mean_n[0],
                         xy[1] + (dom_depth - cur) * mean_n[1]])
    p_lo = to_plane(dom_v[i_lo, :2])
    p_hi = to_plane(dom_v[i_hi, :2])
    base_poly = np.array([p_lo, p_hi])                     # (2,2) E,N

    width = float(np.hypot(*(p_hi - p_lo)))
    return base_poly, zmin, zmax, mean_n, dom, areas, width


# ---------------------------------------------------------------------------
# Rectify one wall using the validated rectifier chain
# ---------------------------------------------------------------------------
def rectify_wall(base_poly, zmin, zmax, cams, seeing_pids, pano_dir,
                 eye_height=2.5, px_per_m=40.0, lon_sign=1.0,
                 max_cam_dist=55.0, top_k=1, smooth_px=201, feather=False,
                 mode="best"):
    """
    mode="best" (default): pick the SINGLE camera that sees this wall best
        (coverage x mean quality) and rectify from it alone -> ONE exposure,
        NO stitching, no tonal steps. Occluders aren't median-removed, but the
        result is clean and seam-free.
    mode="fuse": legacy multi-camera quality_fuse (kept for comparison).
    """
    grid_xyz, (W, H), _eff = mgr.build_facade_grid(base_poly, zmin, zmax, px_per_m,
                                                   margin_frac=0.0)
    facade_centroid = base_poly.mean(0)

    # sample every candidate camera once
    cand = []   # (pid, layer, mask, quality, score)
    for c in cams:
        if c["pid"] not in seeing_pids:
            continue
        pano = cv2.imread(os.path.join(pano_dir, f"{c['pid']}.jpg"))
        if pano is None:
            continue
        dist = math.hypot(c["E"] - facade_centroid[0], c["N"] - facade_centroid[1])
        if dist > max_cam_dist:
            continue
        cam_xyz = (c["E"], c["N"], zmin + eye_height)
        col_normals = mgr.per_column_normals(base_poly, W, np.array([c["E"], c["N"]]))
        layer, mask, quality = mgr.sample_camera(
            grid_xyz, cam_xyz, c["heading"], pano, col_normals, lon_sign=lon_sign)
        cov = float(mask.mean())
        if cov == 0:
            continue
        # score: how much of the wall it covers, weighted by how head-on/close.
        mean_q = float(quality[mask].mean()) if mask.any() else 0.0
        score = cov * mean_q
        cand.append((c["pid"], layer, mask, quality, score, cov))

    if not cand:
        return None, (W, H), []

    if mode == "best":
        cand.sort(key=lambda t: -t[4])              # highest score first
        pid, layer, mask, quality, score, cov = cand[0]
        out = layer.copy()
        out[~mask] = 0                              # uncovered -> black (falls to default look)
        print(f"    best view = {pid} (coverage {cov*100:.0f}%, score {score:.4f}); "
              f"{len(cand)} candidates")
        return out, (W, H), [pid]

    # mode == "fuse": legacy path
    layers = [t[1] for t in cand]; masks = [t[2] for t in cand]; quals = [t[3] for t in cand]
    used = [t[0] for t in cand]
    fused, coverage = mgr.quality_fuse(layers, masks, quals, top_k=top_k,
                                       smooth_px=smooth_px, feather=feather)
    return fused, (W, H), used


# ---------------------------------------------------------------------------
# OBJ assembly: one flat quad per wall + untextured default
# ---------------------------------------------------------------------------
def deskew_to_content(img, thr=10):
    """
    Warp the facade content quad to fill the whole frame (perspective deskew), so
    the texture has NO black tilt-wedges. Needed when the wall geometry comes from
    the LoD2 outline (not the texture's own silhouette): the LoD2 quad UV-maps to
    the full frame, so any black at the frame corners would reappear on the wall.
    Deskewing removes it. Returns the image unchanged if no 4-corner content quad
    is found.
    """
    H, W = img.shape[:2]
    mask = (img.max(2) > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img
    c = max(cnts, key=cv2.contourArea)
    ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2)
    if len(ap) != 4:
        ap = cv2.boxPoints(cv2.minAreaRect(c))         # fall back to rotated bbox
    ap = ap.astype(np.float32)
    s = ap.sum(1)
    d = ap[:, 0] - ap[:, 1]
    src = np.array([ap[np.argmin(s)], ap[np.argmax(d)],
                    ap[np.argmax(s)], ap[np.argmin(d)]], np.float32)  # TL,TR,BR,BL
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR)


def crop_to_content(img, thr=6):
    """
    Crop an extracted facade texture to the bounding box of its non-black
    content, stripping the black bars/margins around the facade. Interior black
    (e.g. an atrium void) is inside the bbox and preserved. Returns the original
    image unchanged if it is entirely black.
    """
    nonblack = img.max(2) > thr
    ys, xs = np.where(nonblack)
    if len(ys) == 0:
        return img
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _point_in_tri(p, a, b, c):
    d1 = (p[0]-b[0])*(a[1]-b[1]) - (a[0]-b[0])*(p[1]-b[1])
    d2 = (p[0]-c[0])*(b[1]-c[1]) - (b[0]-c[0])*(p[1]-c[1])
    d3 = (p[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(p[1]-a[1])
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def earclip(pts):
    """Ear-clipping triangulation of a simple polygon. pts: (N,2). Returns a list
    of index triples into pts. Orients CCW first so ears are convex vertices."""
    pts = np.asarray(pts, float)
    n = len(pts)
    if n < 3:
        return []
    idx = list(range(n))
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i, 0]*pts[j, 1] - pts[j, 0]*pts[i, 1]
    if area < 0:
        idx.reverse()
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 100000:
        guard += 1
        m = len(idx)
        clipped = False
        for k in range(m):
            i0, i1, i2 = idx[(k-1) % m], idx[k], idx[(k+1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cross = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
            if cross <= 0:                      # reflex vertex, not an ear
                continue
            if any(ii not in (i0, i1, i2) and _point_in_tri(pts[ii], a, b, c)
                   for ii in idx):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            clipped = True
            break
        if not clipped:                         # degenerate; bail with a fan
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def build_lod2_outline_mesh(V, F, area, grp, g, base_poly, zmin, zmax, mean_n,
                            width, simplify_m=0.5, px_per_m=20.0,
                            use_all=False):
    """
    Build the wall from the REAL LoD2 front-wall SILHOUETTE (its dominant plane),
    simplified, instead of from the texture. This keeps the wall's original shape
    (its true, possibly stepped/tilted outline) so the textured surface COINCIDES
    with the LoD2 roof/ground (same geometry source) -- no separate flat frame --
    while collapsing the wall's triangle soup to a clean polygon. The facade
    texture is UV-projected onto it (outline bbox -> full texture).

    Rasterises the dominant-plane faces in (u, z), takes the outer contour,
    simplifies with approxPolyDP at an ABSOLUTE tolerance of `simplify_m` metres
    (so roofline notches/steps deeper than that are PRESERVED and only sub-metre
    jaggedness is dropped -- a fraction-of-perimeter tolerance wrongly scaled with
    building size and erased real notches), maps each vertex to the wall plane and
    to a normalised UV. Returns (verts(K,3), uvs(K,2), tris).
    """
    m = grp == g
    faces = F[m]
    fa = area[m]
    tcf = (V[faces[:, 0]] + V[faces[:, 1]] + V[faces[:, 2]]) / 3.0
    depth = tcf @ mean_n
    order = np.argsort(depth)
    lab_sorted = np.zeros(len(order), int)
    ds = depth[order]
    cl = 0
    for i in range(1, len(ds)):
        if ds[i] - ds[i - 1] > 0.8:
            cl += 1
        lab_sorted[i] = cl
    labels = np.empty(len(depth), int)
    labels[order] = lab_sorted
    dom = int(np.argmax([fa[labels == c].sum() for c in range(labels.max() + 1)]))
    sel = faces if use_all else faces[labels == dom]

    horiz = np.array([-mean_n[1], mean_n[0]])
    horiz /= (np.linalg.norm(horiz) + 1e-12)
    u0 = base_poly[0] @ horiz
    ppm = px_per_m
    Wg = max(int(width * ppm) + 1, 2)
    Hg = max(int((zmax - zmin) * ppm) + 1, 2)
    mask = np.zeros((Hg, Wg), np.uint8)
    for f in sel:
        u = V[f][:, :2] @ horiz - u0
        z = V[f][:, 2]
        px = np.clip((u * ppm).astype(np.int32), 0, Wg - 1)
        py = np.clip(((zmax - z) * ppm).astype(np.int32), 0, Hg - 1)
        cv2.fillPoly(mask, [np.stack([px, py], 1)], 255)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return build_rect_mesh(base_poly, zmin, zmax)
    c = max(cnts, key=cv2.contourArea)
    poly = cv2.approxPolyDP(c, simplify_m * ppm, True).reshape(-1, 2).astype(float)
    if len(poly) < 3:
        return build_rect_mesh(base_poly, zmin, zmax)

    (e0, n0), (e1, n1) = base_poly[0], base_poly[1]
    de, dn = e1 - e0, n1 - n0
    verts, uvs, uz = [], [], []
    for px, py in poly:
        uf = min(max((px / ppm) / width, 0.0), 1.0)     # 0..1 along width
        zf = min(max(1.0 - py / (Hg - 1), 0.0), 1.0)    # 0..1 bottom->top
        verts.append([e0 + uf * de, n0 + uf * dn, zmin + zf * (zmax - zmin)])
        uvs.append([uf, zf])                             # texture stretched to wall
        uz.append([uf, zf])
    tris = earclip(np.asarray(uz))
    return np.asarray(verts), np.asarray(uvs), tris


def build_rect_mesh(base_poly, zmin, zmax):
    """Axis-aligned wall rectangle -> (verts(4,3), uvs(4,2), tris). Used for the
    pano-rectify path (texture fills the whole quad)."""
    (e0, n0), (e1, n1) = base_poly[0], base_poly[1]
    verts = np.array([[e0, n0, zmin], [e1, n1, zmin],
                      [e1, n1, zmax], [e0, n0, zmax]])
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    tris = [(0, 1, 2), (0, 2, 3)]
    return verts, uvs, tris


def build_silhouette_mesh(tex_img, base_poly, zmin, zmax,
                          simplify_frac=0.01, thr=10):
    """
    Build the wall as the SIMPLIFIED SILHOUETTE POLYGON of the facade content,
    instead of a bounding rectangle. A rectified facade is a slightly tilted /
    stepped quadrilateral (varying height across its width), so forcing it into
    an axis-aligned rectangle leaves black wedges at the corners. Fitting the
    wall polygon to the true content outline (its real corners) removes them, and
    the polygon shape is preserved (approxPolyDP keeps the corners, drops only
    collinear points) so a plain tilted facade stays a 4-corner quad while a
    genuinely stepped roofline keeps its steps.

    Maps the outline's bbox to the wall (u in [0,width], z in [zmin,zmax]) and
    UV-maps each vertex to the same pixel in the texture -> mesh follows the
    content, texture aligns 1:1, no black. Returns (verts(K,3), uvs(K,2), tris).
    """
    H, W = tex_img.shape[:2]
    mask = (tex_img.max(2) > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return build_rect_mesh(base_poly, zmin, zmax)
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    poly = cv2.approxPolyDP(c, simplify_frac * peri, True).reshape(-1, 2).astype(float)
    if len(poly) < 3:
        return build_rect_mesh(base_poly, zmin, zmax)

    (e0, n0), (e1, n1) = base_poly[0], base_poly[1]
    de, dn = e1 - e0, n1 - n0
    verts, uvs, uz = [], [], []
    for px, py in poly:
        uf = px / (W - 1)                       # 0..1 along the wall width
        zf = 1.0 - py / (H - 1)                 # 0..1 bottom->top
        verts.append([e0 + uf * de, n0 + uf * dn, zmin + zf * (zmax - zmin)])
        uvs.append([px / W, 1.0 - py / H])      # OBJ UV origin bottom-left
        uz.append([uf, zf])
    tris = earclip(np.asarray(uz))
    return np.asarray(verts), np.asarray(uvs), tris


def write_output(out_dir, building_id, walls_out, V, F, textured_face_mask):
    os.makedirs(out_dir, exist_ok=True)
    lines = ["mtllib textured_mesh.mtl"]

    # each wall is a polygon MESH (K verts + K uvs + triangles). Write all wall
    # verts first (recording each wall's v/vt base), then the original mesh verts.
    vcount = 0
    vtcount = 0
    wall_v_base = {}
    wall_vt_base = {}
    for name, w in walls_out.items():
        wall_v_base[name] = vcount
        for v in w["verts"]:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
            vcount += 1
    orig_v_base = vcount
    for v in V:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        vcount += 1
    lines.append("")

    # per-vertex UVs (one vt per wall vertex)
    for name, w in walls_out.items():
        wall_vt_base[name] = vtcount
        for uv in w["uvs"]:
            lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")
            vtcount += 1
    lines.append("")

    # textured walls: one object + material each, the polygon's triangles
    for name, w in walls_out.items():
        vb = wall_v_base[name] + 1               # OBJ 1-based
        tb = wall_vt_base[name] + 1
        lines.append(f"o wall_{name}")
        lines.append(f"usemtl mat_{name}")
        for (i, j, k) in w["tris"]:
            lines.append(f"f {vb+i}/{tb+i} {vb+j}/{tb+j} {vb+k}/{tb+k}")
        lines.append("")

    # untextured remainder: keep TRUE geometry of everything not textured
    lines.append("o default")
    for fi in range(len(F)):
        if textured_face_mask[fi]:
            continue
        face = F[fi] + orig_v_base + 1
        lines.append("f " + " ".join(str(i) for i in face))
    lines.append("")

    with open(os.path.join(out_dir, "textured_mesh.obj"), "w") as fh:
        fh.write("\n".join(lines))

    mtl = []
    for name, w in walls_out.items():
        mtl.append(f"newmtl mat_{name}")
        mtl.append("Ka 1 1 1")
        mtl.append("Kd 1 1 1")
        mtl.append("Ks 0 0 0")
        mtl.append(f"map_Kd {w['tex']}")
        mtl.append("")
    with open(os.path.join(out_dir, "textured_mesh.mtl"), "w") as fh:
        fh.write("\n".join(mtl))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--pano_dir", required=True)
    ap.add_argument("--building_id", required=True)
    ap.add_argument("--out", default="flat_out")
    ap.add_argument("--eye_height", type=float, default=2.5)
    ap.add_argument("--px_per_m", type=float, default=40.0)
    ap.add_argument("--lon_sign", type=float, default=1.0)
    ap.add_argument("--max_cam_dist", type=float, default=55.0,
                    help="drop cameras farther than this (m); 55 matches the "
                         "validated rectifier and avoids oblique/muddy far cams")
    ap.add_argument("--top_k", type=int, default=1,
                    help="1 = hard best-camera per column (sharp, may show tonal "
                         "steps); 2-3 = median of top-k (evens exposure, softer glass)")
    ap.add_argument("--smooth_px", type=int, default=201,
                    help="horizontal smoothing of camera selection (px); larger = "
                         "fewer/softer camera switches -> less visible stitching")
    ap.add_argument("--feather", action="store_true")
    ap.add_argument("--fuse", action="store_true",
                    help="fuse all cameras (legacy, causes tonal seams). Default is "
                         "single best view per wall: one exposure, no stitching.")
    ap.add_argument("--max_grazing", type=float, default=75.0)
    ap.add_argument("--wall_tex", nargs="+", default=[],
                    help="override a wall's texture with a WIDE pre-extracted "
                         "facade image (e.g. name=target_facade_quad.jpg). Pair "
                         "with --wall_frame to resample it by absolute (u,z) so "
                         "the building lands at true metric height (uncovered roof "
                         "band stays black, no vertical stretch). Without a frame "
                         "it is just resized full-quad.")
    ap.add_argument("--wall_frame", nargs="+", default=[],
                    help="name=frame.json of the wide extracted facade (its "
                         "u0/u1/z0/z1/total_len/zmin/zmax mapping).")
    ap.add_argument("--wall_dx", nargs="+", default=[],
                    help="name=dx_px registration shift used for that facade "
                         "(default 0). The wide content sits at raw+dx.")
    ap.add_argument("--only_provided", action="store_true",
                    help="texture ONLY the walls given via --wall_tex; leave every "
                         "other wall as untextured geometry (no pano rectify). Use "
                         "for the CityGML export, which wants a single textured "
                         "front wall + plain side/back walls.")
    ap.add_argument("--no_crop_content", action="store_true",
                    help="disable the default crop-to-content on a --wall_tex "
                         "image (used only in the plain-resize path). By default a "
                         "provided facade texture is cropped to its non-black bbox "
                         "so black bars/margins are removed before it is resized to "
                         "fill the wall quad. No effect when --wall_frame is given "
                         "(that path metric-resamples instead of resizing).")
    ap.add_argument("--wall_simplify", type=float, default=0.5,
                    help="approxPolyDP tolerance in METRES for the --wall_shape lod2 "
                         "wall outline. Roofline notches/steps deeper than this are "
                         "preserved; sub-tolerance jaggedness is dropped. 0.5 keeps "
                         "MSH's front notch (6 verts) and its bigger back notch "
                         "(8 verts).")
    ap.add_argument("--no_deskew", action="store_true",
                    help="disable the perspective deskew of the facade texture "
                         "(applied for --wall_shape lod2/rect to remove tilt-wedge "
                         "black before the LoD2 wall UV-maps to the full frame).")
    ap.add_argument("--wall_shape", choices=["lod2", "texture", "rect"],
                    default="lod2",
                    help="geometry for a --wall_tex wall: 'lod2' (default) fits the "
                         "REAL LoD2 front-wall outline, simplified, so it coincides "
                         "with the LoD2 roof/ground; 'texture' fits the facade "
                         "texture's own silhouette; 'rect' an axis-aligned rectangle "
                         "(may leave black corner wedges).")
    a = ap.parse_args()

    def _kv(items, cast=str):
        d = {}
        for kv in items:
            if "=" not in kv:
                raise SystemExit(f"expected name=value, got '{kv}'")
            k, v = kv.split("=", 1)
            d[k] = cast(v)
        return d
    wall_tex = _kv(a.wall_tex)
    wall_frame = _kv(a.wall_frame)
    wall_dx = _kv(a.wall_dx, int)

    V, F = load_obj(a.obj)
    center = V.mean(0)
    print(f"Loaded {len(V)} verts, {len(F)} triangles.")

    unit, area, tc, good = outward_normals(V, F, center)
    grp = wall_bearing_groups(unit, good)
    cams = camera_positions(a.meta)
    cam_z = V[:, 2].min() + a.eye_height

    names = {0: "north", 90: "east", 180: "south", 270: "west"}
    walls_out = {}
    textured_face_mask = np.zeros(len(F), bool)

    for g in sorted(x for x in set(grp.tolist()) if x >= 0):
        vis, seeing = wall_is_visible(V, F, grp, g, cams, center, cam_z,
                                      max_grazing=a.max_grazing)
        name = names.get(g, str(g))
        if a.only_provided and name not in wall_tex:
            print(f"[{name}] --only_provided: left untextured (not in --wall_tex).")
            continue
        if not vis:
            print(f"[{name}] not camera-visible -> left untextured.")
            continue
        base_poly, zmin, zmax, mean_n, dom, areas, width = dominant_plane_base(
            V, F, area, unit, grp, g)
        print(f"[{name}] visible by {len(seeing)} cams; width {width:.1f} m, "
              f"z [{zmin:.1f},{zmax:.1f}], dominant plane area {areas[dom]:.0f} m2")
        if name in wall_tex:
            # use a pre-extracted facade texture instead of rectifying from panos
            _grid, (W, H), _eff = mgr.build_facade_grid(
                base_poly, zmin, zmax, a.px_per_m, margin_frac=0.0)
            src = cv2.imread(wall_tex[name])
            if src is None:
                print(f"[{name}] --wall_tex image not found: {wall_tex[name]}")
                continue
            if name in wall_frame:
                # metric resample: map this quad's (u in [0,width], absolute z)
                # to the wide facade's pixels via its frame (+dx). z above the
                # facade's zmax samples the black roof band -> stays black.
                import json as _json
                with open(wall_frame[name]) as _fh:
                    fr = _json.load(_fh)
                dx = wall_dx.get(name, 0)
                fu0, fu1 = fr["u0"], fr["u1"]
                fz0, fz1 = fr["z0"], fr["z1"]
                fW, fH = fr["W"], fr["H"]
                flen = fr["total_len"]
                cols = np.linspace(0.0, flen, W)                 # u across this wall
                rows = np.linspace(zmax, zmin, H)                # absolute z, top->bottom
                map_x = ((cols - fu0) / (fu1 - fu0) * (fW - 1) + dx).astype(np.float32)
                map_y = ((fz1 - rows) / (fz1 - fz0) * (fH - 1)).astype(np.float32)
                mx = np.broadcast_to(map_x[None, :], (H, W)).copy()
                my = np.broadcast_to(map_y[:, None], (H, W)).copy()
                fused = cv2.remap(src, mx, my, interpolation=cv2.INTER_AREA,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                print(f"[{name}] metric-resampled external {os.path.basename(wall_tex[name])}"
                      f" -> {W}x{H} (facade z[{fr['zmin']:.1f},{fr['zmax']:.1f}] "
                      f"vs wall z[{zmin:.1f},{zmax:.1f}], dx={dx})")
            else:
                # GENERIC path: strip black bars, then resize the tight facade to
                # fill the wall quad. Works for any building at any resolution and
                # needs no metric frame -- where the LoD2 wall height matches the
                # facade (e.g. 4959322) this equals the metric map; where the LoD2
                # wall is taller/shorter (e.g. MSH) the facade simply fills the
                # wall (a mild aspect stretch) instead of leaving a black band.
                src0 = src
                if not a.no_crop_content:
                    src = crop_to_content(src)
                fused = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
                print(f"[{name}] resized external {os.path.basename(wall_tex[name])}"
                      f" (crop {src0.shape[1]}x{src0.shape[0]} -> {src.shape[1]}x"
                      f"{src.shape[0]} -> wall {W}x{H})")
                # For lod2/rect geometry the wall UV-maps to the FULL frame, so
                # deskew the tilt-wedge black out of the texture first. (The
                # 'texture' shape keeps the tilt -- its mesh follows it.)
                if a.wall_shape in ("lod2", "rect") and not a.no_deskew:
                    fused = deskew_to_content(fused)
                    print(f"[{name}] deskewed facade content to fill frame "
                          f"(no black wedges).")
            used = [f"ext:{os.path.basename(wall_tex[name])}"]
        else:
            fused, (W, H), used = rectify_wall(
                base_poly, zmin, zmax, cams, seeing, a.pano_dir,
                eye_height=a.eye_height, px_per_m=a.px_per_m, lon_sign=a.lon_sign,
                max_cam_dist=a.max_cam_dist, top_k=a.top_k, smooth_px=a.smooth_px,
                feather=a.feather, mode=("fuse" if a.fuse else "best"))
        if fused is None:
            print(f"[{name}] no usable camera layers -> skipped.")
            continue
        tex = f"{a.building_id}_{name}_rectified.jpg"
        os.makedirs(a.out, exist_ok=True)
        cv2.imwrite(os.path.join(a.out, tex), fused)
        print(f"[{name}] rectified {W}x{H} from cams {used} -> {tex}")

        # Frame sidecar: the EXACT base_poly/z-range/px_per_m this tile used.
        # generate_gt_masks.py reads this so GT lands in identical pixels (no
        # centroid re-match, no frame drift). One file per textured wall.
        import json as _json
        frame_meta = {
            "building_id": a.building_id, "wall_name": name,
            "base_poly": np.asarray(base_poly).tolist(),
            "zmin": float(zmin), "zmax": float(zmax),
            "px_per_m": float(a.px_per_m), "W": int(W), "H": int(H),
            "width_m": float(width),
        }
        with open(os.path.join(a.out, f"{a.building_id}_{name}_frame.json"), "w") as _fh:
            _json.dump(frame_meta, _fh, indent=2)

        # Wall geometry for a pre-extracted facade texture:
        #   lod2    -> simplified REAL LoD2 front-wall outline (coincides with the
        #              LoD2 roof/ground; no separate flat frame). DEFAULT.
        #   texture -> the facade texture's own silhouette (true tilted/stepped
        #              corners of the photo).
        #   rect    -> axis-aligned rectangle (legacy; may show black wedges).
        if name in wall_tex and a.wall_shape == "lod2":
            verts, uvs, tris = build_lod2_outline_mesh(
                V, F, area, grp, g, base_poly, zmin, zmax, mean_n, width,
                simplify_m=a.wall_simplify)
            print(f"[{name}] LoD2-outline wall: {len(verts)} verts, {len(tris)} tris "
                  f"(simplify {a.wall_simplify} m).")
        elif name in wall_tex and a.wall_shape == "texture":
            verts, uvs, tris = build_silhouette_mesh(
                fused, base_poly, zmin, zmax, simplify_frac=a.wall_simplify)
            print(f"[{name}] texture-silhouette wall: {len(verts)} verts, "
                  f"{len(tris)} tris (simplify {a.wall_simplify}).")
        else:
            verts, uvs, tris = build_rect_mesh(base_poly, zmin, zmax)
        walls_out[name] = {
            "verts": verts, "uvs": uvs, "tris": tris, "tex": tex,
        }
        # mark this wall's original faces as textured (excluded from default)
        textured_face_mask[grp == g] = True

    if not walls_out:
        print("No visible walls textured. Nothing written.")
        return

    write_output(a.out, a.building_id, walls_out, V, F, textured_face_mask)
    print(f"\nDone. {len(walls_out)} flat wall(s) textured. Output in {a.out}/")


if __name__ == "__main__":
    main()
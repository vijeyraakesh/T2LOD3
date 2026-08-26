"""
debug_wall_mesh.py -- CPU diagnostics for the flat/LoD2-outline textured wall.

Two checks, no GPU required (headless open3d/EGL is unavailable on the Windows
box, so these use matplotlib + numpy only):

  --mode wire   Render a CPU wireframe of the textured wall OBJ (the textured
                wall polygon(s) highlighted) plus optional roof/ground, to eyeball
                whether the textured front COINCIDES with the LoD2 roof/ground
                (the "separate surfaces" check from retrospective ss16-17).

  --mode black  Sample each textured wall face through its per-vertex UVs and
                report the fraction of the wall FACE that lands on black texture
                pixels -- i.e. black actually visible on the wall in the 3D model
                (the 3.4%% -> 0.2%% check). Needs --tex.

  --mode both   Both of the above.

The OBJ is the one written by run_3D_texturing_flat.py: textured walls live in
`o wall_<name>` objects (faces carry `v/vt` indices), everything else is in
`o default` (plain geometry). Examples:

  python debug_wall_mesh.py --mode both \
    --obj  data/pipeline_output/06_run_3Dtexturing/flat_MSH_wall/textured_mesh.obj \
    --tex  data/pipeline_output/06_run_3Dtexturing/flat_MSH_wall/DEHHALKAJ0000pOA_east_rectified.jpg \
    --roof data/pipeline_output/05_run_obj_extraction/DEHHALKAJ0000pOA-RoofSurface.obj \
    --ground data/pipeline_output/05_run_obj_extraction/DEHHALKAJ0000pOA-GroundSurface.obj \
    --out msh_wire.png
"""

import argparse
import numpy as np
import cv2


# ---------------------------------------------------------------------------
# OBJ parsing (keeps textured wall_* objects separate from the default group)
# ---------------------------------------------------------------------------
def parse_obj(path):
    """Return verts(N,3), vts(M,2), wall_faces{name:[(vi,ti)...]}, default_faces."""
    verts, vts = [], []
    wall_faces, default_faces = {}, []
    cur = None
    with open(path, "r", errors="replace") as fh:
        for ln in fh:
            p = ln.split()
            if not p:
                continue
            if p[0] == "v":
                verts.append([float(p[1]), float(p[2]), float(p[3])])
            elif p[0] == "vt":
                vts.append([float(p[1]), float(p[2])])
            elif p[0] == "o":
                cur = ln[2:].strip()
            elif p[0] == "f":
                face = []
                for tok in p[1:]:
                    s = tok.split("/")
                    vi = int(s[0]) - 1
                    ti = int(s[1]) - 1 if len(s) > 1 and s[1] else -1
                    face.append((vi, ti))
                if cur and cur.startswith("wall_"):
                    wall_faces.setdefault(cur, []).append(face)
                else:
                    default_faces.append([v for v, _ in face])
    return (np.asarray(verts, float),
            np.asarray(vts, float) if vts else None,
            wall_faces, default_faces)


def load_plain_obj(path):
    """verts(N,3), faces(list of index lists) for a roof/ground OBJ (no UVs)."""
    verts, faces = [], []
    with open(path, "r", errors="replace") as fh:
        for ln in fh:
            p = ln.split()
            if not p:
                continue
            if p[0] == "v":
                verts.append([float(p[1]), float(p[2]), float(p[3])])
            elif p[0] == "f":
                idx = [int(t.split("/")[0]) - 1 for t in p[1:]]
                for k in range(1, len(idx) - 1):        # fan-triangulate
                    faces.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(verts, float), faces


# ---------------------------------------------------------------------------
# black-fraction check
# ---------------------------------------------------------------------------
def black_fraction(verts, vts, wall_faces, tex, thr=10, samples=40000, seed=0):
    """Fraction of each textured wall face that samples black (<=thr) texture."""
    if vts is None:
        raise SystemExit("OBJ has no vt UVs -- cannot run the black check.")
    Ht, Wt = tex.shape[:2]
    rng = np.random.default_rng(seed)
    out = {}
    for name, faces in wall_faces.items():
        black = tot = 0
        for face in faces:
            uv = np.array([vts[ti] for _, ti in face if ti >= 0])
            if len(uv) < 3:
                continue
            # triangulate the face as a fan, sample barycentric points per tri
            for k in range(1, len(uv) - 1):
                tri = np.array([uv[0], uv[k], uv[k + 1]])
                ab = rng.random((samples // max(len(uv) - 2, 1), 2))
                flip = ab.sum(1) > 1
                ab[flip] = 1 - ab[flip]
                w = np.column_stack([1 - ab[:, 0] - ab[:, 1], ab[:, 0], ab[:, 1]])
                pts = w @ tri
                px = np.clip((pts[:, 0] * (Wt - 1)).astype(int), 0, Wt - 1)
                py = np.clip(((1 - pts[:, 1]) * (Ht - 1)).astype(int), 0, Ht - 1)
                vals = tex[py, px].max(1)
                black += int((vals <= thr).sum())
                tot += len(vals)
        out[name] = (black / tot) if tot else 0.0
    return out


# ---------------------------------------------------------------------------
# CPU wireframe
# ---------------------------------------------------------------------------
def render_wire(verts, wall_faces, default_faces, roof, ground, out_path,
                elev=10, azim=-72):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(111, projection="3d")

    def add(V, faces, color, alpha, lw=0.4):
        if len(faces) == 0:
            return
        ax.add_collection3d(Poly3DCollection(
            [V[np.asarray(f)] for f in faces],
            facecolor=color, edgecolor="k", alpha=alpha, linewidths=lw))

    stack = [verts]
    wall_tris = [[v for v, _ in f] for fs in wall_faces.values() for f in fs]
    add(verts, wall_tris, "cyan", 0.7, 1.2)             # textured wall(s)
    add(verts, default_faces, "lightgray", 0.18)         # other/side walls
    if roof is not None:
        add(roof[0], roof[1], "salmon", 0.3); stack.append(roof[0])
    if ground is not None:
        add(ground[0], ground[1], "palegreen", 0.3); stack.append(ground[0])

    allv = np.vstack(stack)
    c = allv.mean(0)
    r = (allv.max(0) - allv.min(0)).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title("cyan=textured wall  gray=other walls  salmon=roof  green=ground")
    fig.savefig(out_path, dpi=95, bbox_inches="tight")
    print(f"wireframe -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obj", required=True, help="textured_mesh.obj (flat_* wall)")
    ap.add_argument("--tex", help="wall texture image (required for --mode black)")
    ap.add_argument("--roof", help="RoofSurface OBJ (wireframe context)")
    ap.add_argument("--ground", help="GroundSurface OBJ (wireframe context)")
    ap.add_argument("--mode", choices=["wire", "black", "both"], default="both")
    ap.add_argument("--out", default="wall_wire.png", help="wireframe PNG path")
    ap.add_argument("--thr", type=int, default=10, help="black threshold (max ch)")
    ap.add_argument("--elev", type=float, default=10)
    ap.add_argument("--azim", type=float, default=-72)
    a = ap.parse_args()

    verts, vts, wall_faces, default_faces = parse_obj(a.obj)
    print(f"{a.obj}: {len(verts)} verts, wall objects={list(wall_faces)}, "
          f"default faces={len(default_faces)}")

    if a.mode in ("black", "both"):
        if not a.tex:
            raise SystemExit("--mode black needs --tex")
        tex = cv2.imread(a.tex)
        if tex is None:
            raise SystemExit(f"could not read texture: {a.tex}")
        for name, frac in black_fraction(verts, vts, wall_faces, tex,
                                         thr=a.thr).items():
            print(f"[{name}] wall-face black fraction: {frac:.4f} "
                  f"({frac*100:.2f}% visible black)")

    if a.mode in ("wire", "both"):
        roof = load_plain_obj(a.roof) if a.roof else None
        ground = load_plain_obj(a.ground) if a.ground else None
        render_wire(verts, wall_faces, default_faces, roof, ground, a.out,
                    elev=a.elev, azim=a.azim)


if __name__ == "__main__":
    main()

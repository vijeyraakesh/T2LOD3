"""
calibrate_projection.py  --  STEP (a): projection-convention calibration

Goal: verify that we can correctly project a 3D CityGML wall point into the
equirectangular panorama BEFORE building the full model-guided rectifier.

It takes ONE panorama + the building's widest WallSurface, projects the wall's
3D corner/edge points into the panorama, and draws them as coloured dots.
You then LOOK at the output:
   - dots land on the real building facade edges  -> convention is correct
   - dots are offset left/right by a constant      -> yaw sign/offset wrong
   - dots mirrored / increasing the wrong way      -> flip longitude sign

Nothing here samples or rectifies yet. It only draws dots.

--------------------------------------------------------------------------
CONVENTIONS (derived from your code, to be VERIFIED by this script):
  * CityGML CRS  : EPSG:25832 (ETRS89 / UTM32N).  Wall coords are (E, N, H).
  * Camera pos   : metadata lat/lng (WGS84, EPSG:4326) -> reproject to 25832.
  * pano.heading : radians, compass bearing (CW from North) that the CENTRE
                   column of the equirect image faces.  degree = deg(heading).
  * Equirect map : x (col) spans 360 deg of azimuth, left->right = increasing
                   azimuth (to be verified);  centre column == camera heading.
                   y (row) spans 180 deg: top = +90 elev (up), bottom = -90.
  * Camera height: wall-base H + eye height (GSV ~2.5 m). Refine if needed.
--------------------------------------------------------------------------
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
    'bldg': 'http://www.opengis.net/citygml/building/2.0',
    'gml':  'http://www.opengis.net/gml',
}

# WGS84 (lat/lng) -> UTM32N (EPSG:25832), matching the CityGML CRS
_TF = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)


# --------------------------------------------------------------------------
# 1. Parse the widest WallSurface for a building
# --------------------------------------------------------------------------
def get_main_wall_points(gml_path, cam_xy=None):
    """Return Nx3 array of the facade WallSurface the camera faces.

    Selection = the wall the camera actually LOOKS AT. Signals, in priority:
      1. FACING: outward_normal . to_camera  (>0 means the wall faces the camera).
         The outward normal is made robust by orienting it AWAY from the building
         centroid, so we don't depend on polygon winding.
      2. WIDTH: among camera-facing walls, prefer the wider (the main facade).
    This fixes both failure modes:
      - front/back parallel walls: the back wall faces away (facing<0) -> rejected.
      - corner viewpoints: a side wall's normal points sideways, not at the camera
        -> low facing -> the true facade (normal pointing at camera) wins.
    Falls back to widest if cam_xy is None.

    Namespace-agnostic: matches by local tag name so CityGML 1.0 AND 2.0 work.
    """
    def ln(t):
        return t.split('}')[-1] if '}' in t else t
    root = ET.parse(gml_path).getroot()
    raw = []
    for w in root.iter():
        if ln(w.tag) != 'WallSurface':
            continue
        pl = None
        for e in w.iter():
            if ln(e.tag) == 'posList' and e.text:
                pl = e
                break
        if pl is None:
            continue
        v = list(map(float, pl.text.split()))
        pts = np.array([(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), 3)])
        if len(pts) < 4:
            continue
        raw.append(pts)
    if not raw:
        raise ValueError("No WallSurface found in GML.")

    # building centroid (xy) from all wall vertices -> to orient outward normals
    all_xy = np.vstack([p[:, :2] for p in raw])
    bldg_c = all_xy.mean(0)

    cands = []
    for pts in raw:
        xy = pts[:, :2]
        # dominant horizontal direction of this wall (PCA) -> in-plane axis
        c = xy.mean(0)
        _, _, vt = np.linalg.svd(xy - c)
        d = vt[0]
        width = float((xy @ d).max() - (xy @ d).min())
        nrm = np.array([-d[1], d[0]])
        nrm /= (np.hypot(*nrm) + 1e-9)
        # orient outward: point away from the building centroid
        if np.dot(nrm, c - bldg_c) < 0:
            nrm = -nrm
        height = float(pts[:, 2].max() - pts[:, 2].min())
        cands.append(dict(pts=pts, width=width, height=height, c=c, nrm=nrm))

    # Drop thin horizontal strips (floor-slab / parapet-edge polygons LoD2 tags as
    # WallSurface, ~0.2 m tall but full-facade-wide) so the overlay picks the same
    # real facade the rectifier does -- otherwise the projected dots collapse into a
    # tiny cluster on the horizon (the sliver signature). Keep the raw set if the
    # gate would remove everything (genuinely tiny building).
    MIN_H = 2.5
    tall = [k for k in cands if k['height'] >= MIN_H]
    cands = tall if tall else cands

    if cam_xy is None:
        chosen = max(cands, key=lambda k: k['width'])
        return chosen['pts']

    cam = np.asarray(cam_xy, float)
    max_w = max(k['width'] for k in cands)
    for k in cands:
        to_cam = cam - k['c']
        to_cam /= (np.linalg.norm(to_cam) + 1e-9)
        k['facing'] = float(np.dot(k['nrm'], to_cam))
        k['dist'] = float(np.linalg.norm(cam - k['c']))

    # Keep walls that face the camera at all. Among them, prefer the WIDE facade
    # over a narrow end wall that happens to face the camera more head-on (the
    # corner-viewpoint failure). So width dominates once facing clears a floor;
    # facing only breaks ties between comparably-wide walls.
    facing_walls = [k for k in cands if k['facing'] > 0.1]
    pool = facing_walls if facing_walls else cands
    for k in pool:
        # width-dominant score; facing is a smaller additive nudge. A 27m wall at
        # facing 0.5 (0.5+... ) beats a 14m wall at facing 0.9.
        k['score'] = (k['width'] / max_w) + 0.25 * k['facing']
    chosen = max(pool, key=lambda k: k['score'])
    print(f"  wall pick: {len(cands)} walls, {len(facing_walls)} face camera; "
          f"chose facing={chosen['facing']:+.2f} width={chosen['width']:.1f}m "
          f"dist={chosen['dist']:.1f}m score={chosen['score']:.2f}")
    return chosen['pts']
    return chosen['pts']


def facade_corner_and_edge_points(wall_pts, n_edge=12):
    """
    From the raw (possibly curved) wall polyline, build a set of test points:
      - the 4 extreme corners (2 horizontal ends x 2 heights)
      - a row of points sampled along the base and along the top edge
    Returns Nx3 array and a list of labels for colouring.
    """
    xy = wall_pts[:, :2]
    z = wall_pts[:, 2]
    zmin, zmax = z.min(), z.max()

    # principal horizontal direction via PCA on xy
    c = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - c)
    d = vt[0]
    proj = (xy - c) @ d
    i_lo, i_hi = proj.argmin(), proj.argmax()
    left_xy, right_xy = xy[i_lo], xy[i_hi]

    pts, labels = [], []

    # 4 corners
    pts.append([left_xy[0],  left_xy[1],  zmin]); labels.append('corner')
    pts.append([left_xy[0],  left_xy[1],  zmax]); labels.append('corner')
    pts.append([right_xy[0], right_xy[1], zmin]); labels.append('corner')
    pts.append([right_xy[0], right_xy[1], zmax]); labels.append('corner')

    # base + top edge samples (interpolate straight line end-to-end)
    for k in range(n_edge + 1):
        t = k / n_edge
        ex = left_xy[0] + t * (right_xy[0] - left_xy[0])
        ey = left_xy[1] + t * (right_xy[1] - left_xy[1])
        pts.append([ex, ey, zmin]); labels.append('base')
        pts.append([ex, ey, zmax]); labels.append('top')

    return np.array(pts, dtype=float), labels


# --------------------------------------------------------------------------
# 2. Project a 3D world point into the equirectangular panorama
# --------------------------------------------------------------------------
def project_to_equirect(world_pt, cam_xyz, cam_heading_deg, img_w, img_h,
                        lon_sign=+1.0):
    """
    world_pt : (E, N, H) in EPSG:25832
    cam_xyz  : (E, N, H) camera centre in EPSG:25832
    cam_heading_deg : panorama centre-column bearing (deg, CW from North)
    lon_sign : +1 or -1, horizontal wrap direction (the thing we're verifying)

    Returns (col, row) pixel, or None if behind/degenerate.
    """
    dx = world_pt[0] - cam_xyz[0]      # East
    dy = world_pt[1] - cam_xyz[1]      # North
    dz = world_pt[2] - cam_xyz[2]      # Up

    # Compass bearing to the point: CW from North => atan2(East, North)
    bearing = math.degrees(math.atan2(dx, dy))     # -180..180, 0 = North

    # Azimuth relative to camera heading (which sits at image centre column)
    az = (bearing - cam_heading_deg) * lon_sign
    az = ((az + 180.0) % 360.0) - 180.0            # wrap to -180..180

    # Horizontal distance & elevation angle
    horiz = math.hypot(dx, dy)
    elev = math.degrees(math.atan2(dz, horiz))     # -90..90

    # Equirect pixel mapping
    col = (az / 360.0 + 0.5) * img_w               # centre col = az 0
    row = (0.5 - elev / 180.0) * img_h             # top = +90 elev
    return col, row


# --------------------------------------------------------------------------
# 3. Main calibration routine
# --------------------------------------------------------------------------
def run_calibration(gml_path, pano_path, meta_csv, pid, out_path,
                    lon_sign=+1.0, eye_height=2.5):
    # --- panorama ---
    pano = cv2.imread(pano_path)
    if pano is None:
        raise FileNotFoundError(f"Panorama not found: {pano_path}")
    img_h, img_w = pano.shape[:2]
    print(f"Panorama: {img_w} x {img_h}")

    # --- camera metadata (lat/lng/heading) for this pid ---
    df = pd.read_csv(meta_csv)
    # Compare as strings: Mapillary pids are pure integers (read as int64), while
    # GSV pids are alphanumeric (read as object) -- stringify both to match either.
    row = df[df['pid'].astype(str) == str(pid)]
    if row.empty:
        raise ValueError(f"pid {pid} not in {meta_csv}")
    row = row.iloc[0]
    lat, lng = float(row['lat']), float(row['lng'])
    # 'degree' is deg(pano.heading); fall back to converting 'heading' if absent
    if 'degree' in row and not pd.isna(row['degree']):
        heading_deg = float(row['degree'])
    else:
        heading_deg = math.degrees(float(row['heading']))
    cam_e, cam_n = _TF.transform(lng, lat)
    print(f"Camera pid={pid}  heading={heading_deg:.2f} deg  "
          f"UTM=({cam_e:.2f},{cam_n:.2f})")

    # --- wall geometry (camera-aware: pick the facade the camera faces) ---
    wall_pts = get_main_wall_points(gml_path, cam_xy=(cam_e, cam_n))
    z_base = wall_pts[:, 2].min()
    cam_xyz = (cam_e, cam_n, z_base + eye_height)
    test_pts, labels = facade_corner_and_edge_points(wall_pts)

    # --- project & draw ---
    colours = {'corner': (0, 0, 255),   # red
               'base':   (0, 255, 255), # yellow
               'top':    (255, 0, 0)}   # blue
    canvas = pano.copy()

    # Draw the horizon line (elevation 0) as a reference: row = img_h/2
    horizon_row = int(img_h * 0.5)
    cv2.line(canvas, (0, horizon_row), (img_w, horizon_row), (0, 255, 0), 2)
    cv2.putText(canvas, "HORIZON (elev 0)", (20, horizon_row - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    n_draw = 0
    for p, lab in zip(test_pts, labels):
        res = project_to_equirect(p, cam_xyz, heading_deg, img_w, img_h,
                                  lon_sign=lon_sign)
        if res is None:
            continue
        col, rowpx = res
        col = int(col % img_w)
        rowpx = int(rowpx)
        if 0 <= rowpx < img_h:
            r = 22 if lab == 'corner' else 9
            cv2.circle(canvas, (col, rowpx), r, colours[lab], -1)
            cv2.circle(canvas, (col, rowpx), r, (255, 255, 255), 2)
            n_draw += 1

    print(f"Drew {n_draw} projected points (lon_sign={lon_sign:+.0f})")

    # --- NUMERIC diagnostics for the 4 corners ---
    print("\n=== CORNER DIAGNOSTICS (az relative to heading, elevation) ===")
    for p, lab in zip(test_pts, labels):
        if lab != 'corner':
            continue
        dx = p[0] - cam_xyz[0]; dy = p[1] - cam_xyz[1]; dz = p[2] - cam_xyz[2]
        bearing = math.degrees(math.atan2(dx, dy))
        az = ((bearing - heading_deg + 180) % 360) - 180
        horiz = math.hypot(dx, dy)
        elev = math.degrees(math.atan2(dz, horiz))
        col = int(((az * lon_sign) / 360.0 + 0.5) * img_w) % img_w
        rowpx = int((0.5 - elev / 180.0) * img_h)
        print(f"  corner z={p[2]:6.2f}  horiz_dist={horiz:6.1f}m  "
              f"az={az:+7.1f}  elev={elev:+6.1f}  -> col={col:5d} row={rowpx:5d}")
    print(f"\ncam_xyz = ({cam_xyz[0]:.2f}, {cam_xyz[1]:.2f}, {cam_xyz[2]:.2f})")
    print("Interpret: base corners (low z) should have elev NEAR 0 (near horizon).")
    print("If base elev is strongly positive, camera z is too LOW or dist wrong.")
    print("If base elev is strongly negative, camera z is too HIGH.")
    cv2.imwrite(out_path, canvas)
    print(f"Saved calibration overlay -> {out_path}")
    print("\nINSPECT THE OUTPUT:")
    print("  * Red dots  = facade corners  (should sit on the building's 4 corners)")
    print("  * Yellow    = base edge line  (should trace the ground line of the wall)")
    print("  * Blue      = roof edge line  (should trace the roofline of the wall)")
    print("  If dots are shifted sideways by a constant  -> heading offset wrong.")
    print("  If dots run the WRONG way (mirrored)         -> rerun with --lon_sign -1.")


def run_batch(gml_path, pano_dir, meta_csv, out_dir,
              lon_sign=+1.0, eye_height=2.5):
    """Run calibration for EVERY pid in the metadata CSV -> one overlay each."""
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(meta_csv)
    print(f"Batch calibration over {len(df)} cameras -> {out_dir}\n")
    summary = []
    # Iterate the pid COLUMN directly (not via iterrows): iterrows builds a Series
    # per row and, when every column is numeric (e.g. building_id written as an
    # int), upcasts int64 pids to float64 -> str() appends ".0" and no pano matches.
    # Reading the column keeps its native dtype (int64 Mapillary ids / object GSV
    # hashes), so str() is exact either way.
    for pid_val in df['pid']:
        pid = str(pid_val)
        pano_path = os.path.join(pano_dir, f"{pid}.jpg")
        if not os.path.exists(pano_path):
            print(f"  skip {pid}: panorama not found at {pano_path}")
            summary.append((pid, "NO PANO"))
            continue
        out_path = os.path.join(out_dir, f"calib_{pid}.jpg")
        try:
            run_calibration(gml_path, pano_path, meta_csv, pid, out_path,
                            lon_sign=lon_sign, eye_height=eye_height)
            summary.append((pid, "ok"))
        except Exception as e:
            print(f"  ERROR {pid}: {e}")
            summary.append((pid, f"ERROR {e}"))
        print("-" * 60)

    print("\n=== BATCH SUMMARY ===")
    for pid, status in summary:
        print(f"  {pid}: {status}")
    print(f"\nOpen the overlays in {out_dir} and check each one:")
    print("  GOOD  = red/yellow/blue dots sit on THIS building's facade")
    print("  BAD   = dots in sky / on wrong building / mirrored")
    print("Flag any BAD pid so it can be excluded from fusion.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--gml', required=True, help="Path to building .gml")
    ap.add_argument('--pano', help="Single panorama .jpg (single mode)")
    ap.add_argument('--pano_dir', help="Folder of {pid}.jpg panoramas (batch mode)")
    ap.add_argument('--meta', required=True, help="gsv_metadata / geofov CSV")
    ap.add_argument('--pid', help="single pid (single mode)")
    ap.add_argument('--out', default="calibration_overlay.jpg",
                    help="output file (single) or output FOLDER (batch)")
    ap.add_argument('--lon_sign', type=float, default=1.0)
    ap.add_argument('--eye_height', type=float, default=2.5)
    ap.add_argument('--batch', action='store_true',
                    help="process ALL pids in --meta using --pano_dir")
    args = ap.parse_args()

    if args.batch:
        if not args.pano_dir:
            ap.error("--batch requires --pano_dir")
        run_batch(args.gml, args.pano_dir, args.meta, args.out,
                  lon_sign=args.lon_sign, eye_height=args.eye_height)
    else:
        if not (args.pano and args.pid):
            ap.error("single mode requires --pano and --pid")
        run_calibration(args.gml, args.pano, args.meta, args.pid, args.out,
                        lon_sign=args.lon_sign, eye_height=args.eye_height)
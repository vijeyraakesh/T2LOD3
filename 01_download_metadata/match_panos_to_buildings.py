"""match_panos_to_buildings.py -- LOCAL spatial join, ZERO Mapillary API calls.

Takes the pano points discovered by discover_panos_mvt.py (panos.csv) and the whole
HAMBURG_LOD2 tile set, and finds which LoD2 buildings have street-level 360 coverage:
for every building footprint it counts the panos within --max_dist metres and records
their pids. This is the pano-first -> building link, done entirely offline.

Only the LoD2 tiles that actually overlap the pano extent are parsed (selected by the
tile filename's UTM km index), so it stays fast even against the full 783-tile set.

Output: <out>/candidates.csv, one row per building with >= --min_panos nearby panos,
sorted by pano count:
  building_id, tile_file, centroid_lon, centroid_lat, n_panos, nearest_m, pano_pids

Next steps per candidate (no bulk API):
  * split the tile:   python split_citygml.py  (its tile_file)  -> building_<id>.gml
  * download its panos: download_metadata_mapillary.py --center <lat> <lon> --radius_m ..
    (or filter to the listed pano_pids).
"""

import os
import re
import csv
import glob
import argparse
import xml.etree.ElementTree as ET

from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
from pyproj import Transformer

GML_ID = "{http://www.opengis.net/gml}id"


def parse_buildings(gml_path):
    """Yield (gml_id, ground_polygon) for every Building in a CityGML tile (1.0/2.0)."""
    try:
        root = ET.parse(gml_path).getroot()
    except Exception as e:
        print(f"  parse error {os.path.basename(gml_path)}: {e}")
        return
    for el in root.iter():
        if el.tag.split("}")[-1] != "Building":
            continue
        gid = el.get(GML_ID)
        gs = el.find(".//{*}GroundSurface")
        if gs is None or not gid:
            continue
        pos = gs.find(".//{*}posList")
        if pos is None or not pos.text:
            continue
        c = list(map(float, pos.text.split()))
        pts = [(c[i], c[i + 1]) for i in range(0, len(c), 3)]
        if len(pts) >= 3:
            try:
                poly = Polygon(pts)
                if poly.is_valid and poly.area > 0:
                    yield gid, poly
            except Exception:
                continue


def tile_km_bounds(path):
    """UTM (E,N) km-index bbox of a LoD2 tile from its filename; None if no match."""
    m = re.search(r"_(\d+)_(\d+)_\d+_HH", os.path.basename(path))
    if not m:
        return None
    e, n = int(m.group(1)) * 1000, int(m.group(2)) * 1000
    return (e, n, e + 1000, n + 1000)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panos", required=True, help="panos.csv from discover_panos_mvt.py.")
    ap.add_argument("--lod2_dir", required=True, help="Folder of HAMBURG_LOD2 tile GMLs.")
    ap.add_argument("--out", required=True, help="Output folder for candidates.csv.")
    ap.add_argument("--crs", default="EPSG:25832", help="Projected CRS of the LoD2 model.")
    ap.add_argument("--max_dist", type=float, default=25.0,
                    help="A pano counts for a building if within this many metres of its footprint.")
    ap.add_argument("--min_panos", type=int, default=3,
                    help="Only list buildings with at least this many nearby panos.")
    ap.add_argument("--panos_only", action="store_true", default=True,
                    help="Use only is_pano rows from panos.csv (default).")
    args = ap.parse_args()

    # --- load panos, project to UTM ---
    to_utm = Transformer.from_crs("EPSG:4326", args.crs, always_xy=True)
    to_wgs = Transformer.from_crs(args.crs, "EPSG:4326", always_xy=True)
    pano_pts, pano_pids = [], []
    with open(args.panos, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if args.panos_only and str(row.get("is_pano", "True")).lower() in ("false", "0"):
                continue
            e, n = to_utm.transform(float(row["lon"]), float(row["lat"]))
            pano_pts.append(Point(e, n))
            pano_pids.append(row["pid"])
    if not pano_pts:
        raise SystemExit("No panos in the input CSV.")
    xs = [p.x for p in pano_pts]
    ys = [p.y for p in pano_pts]
    pano_bbox = (min(xs), min(ys), max(xs), max(ys))
    tree = STRtree(pano_pts)
    print(f"loaded {len(pano_pts)} panos; UTM extent "
          f"E[{pano_bbox[0]:.0f},{pano_bbox[2]:.0f}] N[{pano_bbox[1]:.0f},{pano_bbox[3]:.0f}]")

    # --- select only LoD2 tiles overlapping the pano extent (+max_dist pad) ---
    pad = args.max_dist
    pminx, pminy, pmaxx, pmaxy = pano_bbox
    tiles = []
    for p in glob.glob(os.path.join(args.lod2_dir, "*.gml")):
        b = tile_km_bounds(p)
        if not b:
            continue
        if b[0] <= pmaxx + pad and b[2] >= pminx - pad and \
           b[1] <= pmaxy + pad and b[3] >= pminy - pad:
            tiles.append(p)
    print(f"{len(tiles)} LoD2 tile(s) overlap the pano extent")
    if not tiles:
        raise SystemExit("No LoD2 tiles overlap the panos. Check --lod2_dir / CRS.")

    # --- per building: count panos within max_dist ---
    os.makedirs(args.out, exist_ok=True)
    results = []
    for tp in tiles:
        n_b = 0
        for gid, poly in parse_buildings(tp):
            n_b += 1
            idxs = tree.query(poly.buffer(args.max_dist))  # shapely 2: integer indices
            hits = []
            nearest = None
            for j in idxs:
                d = poly.distance(pano_pts[int(j)])
                if d <= args.max_dist:
                    hits.append(pano_pids[int(j)])
                    nearest = d if nearest is None else min(nearest, d)
            if len(hits) >= args.min_panos:
                c = poly.centroid
                lon, lat = to_wgs.transform(c.x, c.y)
                results.append({
                    "building_id": gid,
                    "tile_file": os.path.basename(tp),
                    "centroid_lon": round(lon, 7),
                    "centroid_lat": round(lat, 7),
                    "n_panos": len(hits),
                    "nearest_m": round(nearest, 1),
                    "pano_pids": " ".join(hits),
                })
        print(f"  {os.path.basename(tp)}: {n_b} buildings scanned")

    results.sort(key=lambda r: r["n_panos"], reverse=True)
    csv_path = os.path.join(args.out, "candidates.csv")
    fields = ["building_id", "tile_file", "centroid_lon", "centroid_lat",
              "n_panos", "nearest_m", "pano_pids"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(r)

    print(f"\n{len(results)} candidate building(s) with >= {args.min_panos} panos "
          f"within {args.max_dist:.0f} m -> {csv_path}")
    for r in results[:10]:
        print(f"  {r['building_id']}  {r['tile_file']}  "
              f"panos={r['n_panos']}  nearest={r['nearest_m']}m")


if __name__ == "__main__":
    main()

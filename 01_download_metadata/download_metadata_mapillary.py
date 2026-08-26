"""Download 360-degree panoramas + metadata from Mapillary (drop-in stage-01
alternative to download_metadata.py, which uses Google Street View / streetlevel).

Why this exists: the `streetlevel` GSV path is currently broken, so we source
panoramas from Mapillary instead. The rest of the T2LOD3 pipeline is unchanged --
it only needs, per building area:
  * equirectangular 360-degree panoramas named  <pid>.jpg  in one folder, and
  * a metadata CSV with columns  pid, lat, lng, heading, degree  (+ date, location).

This script produces exactly that contract, so stage 02 (geofov) and stage 03
(model_guided_rectifier) consume it with no changes.

IMPORTANT -- only EQUIRECTANGULAR panoramas are usable. Mapillary hosts both flat
(perspective) and spherical images; the rectifier samples the full sphere via
az/elev (col = (az/360 + 0.5)*W), so this script keeps only camera_type in
{spherical, equirectangular} by default.

Auth: needs a free Mapillary access token (register an app at
https://www.mapillary.com/dashboard/developers -> Client token "MLY|..."). Pass it
with --token or set the MAPILLARY_TOKEN environment variable. Account creation and
credential entry are the user's responsibility; this script never stores the token.

Heading convention: the pipeline treats a pano's `degree` as the bearing (CW from
North) that the image CENTRE column points to. Mapillary's compass_angle is the
camera heading; for its equirectangular panos the centre column corresponds to that
heading. If rectified tiles come out horizontally rotated, correct it empirically
with --heading_offset (added to every compass_angle) and re-run -- no code edit.
"""

import os
import csv
import math
import time
import shutil
import argparse
from datetime import datetime, timezone

import requests

GRAPH = "https://graph.mapillary.com/images"
PANO_TYPES = {"spherical", "equirectangular"}
FIELDS = (
    "id,geometry,computed_geometry,compass_angle,computed_compass_angle,"
    "camera_type,captured_at,width,height,thumb_original_url,thumb_2048_url"
)


def bbox_from_center(lat, lon, radius_m):
    """Return (minLon, minLat, maxLon, maxLat) for a square around (lat, lon)."""
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(0.05, math.cos(math.radians(lat))))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def to_month(captured_at):
    """Mapillary captured_at is ms since epoch (UTC) -> 'YYYY-MM' (or '')."""
    if captured_at in (None, ""):
        return ""
    try:
        dt = datetime.fromtimestamp(int(captured_at) / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m")
    except Exception:
        return ""


def fetch_images(token, bbox, limit, start_date=None, end_date=None,
                 pano_only=True):
    """Yield image records from the Graph API within bbox, following paging."""
    params = {
        "access_token": token,
        "fields": FIELDS,
        "bbox": ",".join(f"{v:.7f}" for v in bbox),
        "limit": 2000,
    }
    if start_date:
        params["start_captured_at"] = start_date  # ISO8601, e.g. 2018-01-01
    if end_date:
        params["end_captured_at"] = end_date
    url, first = GRAPH, True
    seen, yielded = set(), 0
    while url:
        resp = requests.get(url, params=params if first else None, timeout=60)
        first = False
        if resp.status_code != 200:
            raise RuntimeError(f"Mapillary API {resp.status_code}: {resp.text[:300]}")
        payload = resp.json()
        for rec in payload.get("data", []):
            rid = rec.get("id")
            if not rid or rid in seen:
                continue
            if pano_only and rec.get("camera_type") not in PANO_TYPES:
                continue
            seen.add(rid)
            yield rec
            yielded += 1
            if limit and yielded >= limit:
                return
        url = payload.get("paging", {}).get("next")


def fetch_by_id(token, pid):
    """Fetch a single image's record by id via the Entity API (60k/min tier)."""
    r = requests.get(f"{GRAPH.rsplit('/', 1)[0]}/{pid}",
                     params={"access_token": token, "fields": FIELDS}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Mapillary API {r.status_code} for id {pid}: {r.text[:200]}")
    rec = r.json()
    rec.setdefault("id", pid)
    return rec


def fetch_by_id_stream(token, pids):
    """Yield image records for a list of ids; skip individual failures."""
    for pid in pids:
        try:
            yield fetch_by_id(token, pid)
        except Exception as e:
            print(f"  FAIL id {pid}: {e}")


def coords_of(rec):
    """Prefer SfM-refined computed_geometry; fall back to raw geometry. (lat, lng)."""
    for key in ("computed_geometry", "geometry"):
        geom = rec.get(key)
        if geom and geom.get("coordinates"):
            lon, lat = geom["coordinates"][0], geom["coordinates"][1]
            return lat, lon
    return None, None


def heading_of(rec, offset_deg):
    """Prefer computed_compass_angle; fall back to compass_angle. Degrees CW from N."""
    for key in ("computed_compass_angle", "compass_angle"):
        val = rec.get(key)
        if val is not None:
            return (float(val) + offset_deg) % 360.0
    return None


def download_image(url, path, timeout=120):
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token", default=os.environ.get("MAPILLARY_TOKEN"),
                    help="Mapillary access token (or set MAPILLARY_TOKEN).")
    # Area selection: either an explicit bbox OR a centre + radius.
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"),
                    help="Bounding box in lon/lat degrees.")
    ap.add_argument("--center", nargs=2, type=float, metavar=("LAT", "LON"),
                    help="Centre lat lon (used with --radius_m).")
    ap.add_argument("--radius_m", type=float, default=60.0,
                    help="Half-size of the square around --center, metres (default 60).")
    ap.add_argument("--pids", nargs="+", default=None,
                    help="Fetch these exact image ids by Entity API (from discovery). "
                         "Bypasses the bbox scan; natural dedup when --out is shared.")
    ap.add_argument("--out", required=True, help="Output folder for <pid>.jpg + CSV.")
    ap.add_argument("--cache_dir", default=None,
                    help="Shared pano cache: a <pid>.jpg here is copied to --out "
                         "instead of re-downloading; new downloads are also cached. "
                         "Lets per-building --out folders stay deduped at the API.")
    ap.add_argument("--csv_name", default="mapillary_metadata.csv",
                    help="Metadata CSV filename written into --out.")
    ap.add_argument("--location", default="", help="Free-text location label for the CSV.")
    ap.add_argument("--limit", type=int, default=0, help="Max panoramas to download (0 = all).")
    ap.add_argument("--start_date", default=None, help="Only images captured on/after (ISO date).")
    ap.add_argument("--end_date", default=None, help="Only images captured on/before (ISO date).")
    ap.add_argument("--image_field", choices=["thumb_original_url", "thumb_2048_url"],
                    default="thumb_original_url",
                    help="Which resolution to download (original = full res).")
    ap.add_argument("--allow_flat", action="store_true",
                    help="Also keep flat/perspective images (NOT usable by the rectifier).")
    ap.add_argument("--heading_offset", type=float, default=0.0,
                    help="Degrees added to every compass_angle (empirical center-column fix).")
    ap.add_argument("--metadata_only", action="store_true",
                    help="Write the CSV but do not download image files.")
    args = ap.parse_args()

    if not args.token:
        ap.error("No token. Pass --token or set MAPILLARY_TOKEN "
                 "(free: mapillary.com/dashboard/developers).")
    if args.pids:
        source = fetch_by_id_stream(args.token, args.pids)
        print(f"fetching {len(args.pids)} image id(s) by Entity API")
    elif args.bbox:
        source = fetch_images(args.token, tuple(args.bbox), args.limit,
                              args.start_date, args.end_date, pano_only=not args.allow_flat)
        print(f"bbox (lon/lat): {tuple(args.bbox)}")
    elif args.center:
        bbox = bbox_from_center(args.center[0], args.center[1], args.radius_m)
        source = fetch_images(args.token, bbox, args.limit,
                              args.start_date, args.end_date, pano_only=not args.allow_flat)
        print(f"bbox (lon/lat): {bbox}")
    else:
        ap.error("Specify --pids, --bbox, or --center LAT LON [--radius_m R].")

    os.makedirs(args.out, exist_ok=True)
    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)
    print(f"filtering to {'ANY camera' if args.allow_flat else 'spherical/equirectangular panoramas'}")

    rows, n_pano, n_flat, n_fail = [], 0, 0, 0
    for rec in source:
        if args.pids and not args.allow_flat and rec.get("camera_type") not in PANO_TYPES:
            n_flat += 1
            continue
        pid = rec["id"]
        ctype = rec.get("camera_type")
        lat, lng = coords_of(rec)
        deg = heading_of(rec, args.heading_offset)
        if lat is None or deg is None:
            print(f"  skip {pid}: missing geometry/compass")
            n_fail += 1
            continue
        if ctype in PANO_TYPES:
            n_pano += 1
        else:
            n_flat += 1

        if not args.metadata_only:
            url = rec.get(args.image_field) or rec.get("thumb_2048_url")
            if not url:
                print(f"  skip {pid}: no image url in response")
                n_fail += 1
                continue
            path = os.path.join(args.out, f"{pid}.jpg")
            cache_path = os.path.join(args.cache_dir, f"{pid}.jpg") if args.cache_dir else None
            if os.path.exists(path):
                print(f"  have  {pid}.jpg")
            elif cache_path and os.path.exists(cache_path):
                shutil.copyfile(cache_path, path)   # dedup: pulled from shared cache
                print(f"  cache {pid}.jpg")
            else:
                try:
                    download_image(url, path)
                    if cache_path:                  # seed the shared cache
                        shutil.copyfile(path, cache_path)
                    print(f"  saved {pid}.jpg  ({ctype}, {rec.get('width')}x{rec.get('height')})")
                except Exception as e:
                    print(f"  FAIL  {pid}: {e}")
                    n_fail += 1
                    continue

        rows.append({
            "pid": pid,
            "lat": lat,
            "lng": lng,
            "heading": math.radians(deg),   # radians, matches GSV metadata 'heading'
            "degree": deg,                  # degrees CW from North (rectifier uses this)
            "date": to_month(rec.get("captured_at")),
            "location": args.location,
            "camera_type": ctype,
        })

    csv_path = os.path.join(args.out, args.csv_name)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["index", "pid", "lat", "lng", "heading",
                                          "degree", "date", "location", "camera_type"])
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"index": i, **r})

    print(f"\nDone. panos={n_pano} flat={n_flat} failed={n_fail}")
    print(f"metadata: {csv_path}  ({len(rows)} rows)")
    if not args.allow_flat and n_pano == 0:
        print("WARNING: no equirectangular panoramas found in this bbox. "
              "This area may only have flat imagery -- try a larger radius or a "
              "different street. The rectifier CANNOT use flat images.")


if __name__ == "__main__":
    main()

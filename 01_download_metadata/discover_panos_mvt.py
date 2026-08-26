"""discover_panos_mvt.py -- ban-safe Mapillary 360-pano discovery via VECTOR TILES.

Why vector tiles (not the Graph /images API): the Graph image-search has no
camera_type filter, so a dense urban bbox returns tens of thousands of (mostly
flat) images across ~30 paginated requests -- the fast way to hit rate limits.
The `mly1_public` vector tiles are the SAME tiles that draw Mapillary's green
coverage lines: ONE compact binary request per ~1.5 km map tile regardless of image
density, and each point in the `image` layer already carries `is_pano`. So we
discover every 360 pano in a region with roughly one request per tile.

Ban-safety built in:
  * every tile is cached to disk (--cache_dir); a re-run over the same area makes
    ZERO network calls,
  * --sleep throttles between *network* fetches (cached tiles don't sleep),
  * --max_tiles refuses to start if the region needs more tiles than you allow,
    so an over-wide bbox can't silently launch a huge scan.

Output: <out>/panos.csv with columns
  pid, lon, lat, compass_angle, captured_at, sequence_id, quality_score, z, x, y
which feeds match_panos_to_buildings.py (a 0-API local spatial join).

Token: --token or MAPILLARY_TOKEN (free; see README_mapillary.md).
"""

import os
import csv
import time
import argparse

import requests
import mercantile
import mapbox_vector_tile as mvt

TILE_URL = "https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}"


def bbox_from_center(lat, lon, radius_m):
    import math
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(0.05, math.cos(math.radians(lat))))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def bbox_from_tiles(tile_paths):
    """Union lon/lat bbox of LoD2 tile files named ..._<E_km>_<N_km>_1_HH.gml."""
    import re
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    minlon = minlat = 1e18
    maxlon = maxlat = -1e18
    used = 0
    for p in tile_paths:
        m = re.search(r"_(\d+)_(\d+)_\d+_HH", os.path.basename(p))
        if not m:
            continue
        used += 1
        e = int(m.group(1)) * 1000
        n = int(m.group(2)) * 1000
        for E in (e, e + 1000):
            for N in (n, n + 1000):
                lon, lat = tr.transform(E, N)
                minlon, maxlon = min(minlon, lon), max(maxlon, lon)
                minlat, maxlat = min(minlat, lat), max(maxlat, lat)
    if not used:
        raise SystemExit("No tile filenames matched the LoD2 naming pattern.")
    return (minlon, minlat, maxlon, maxlat)


def fetch_tile(z, x, y, token, cache_dir, sleep):
    """Return (raw_bytes, from_cache). Caches to disk; sleeps only on network."""
    cache = os.path.join(cache_dir, f"{z}_{x}_{y}.mvt")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return f.read(), True
    r = requests.get(TILE_URL.format(z=z, x=x, y=y),
                     params={"access_token": token}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"tile {z}/{x}/{y}: HTTP {r.status_code} {r.text[:200]}")
    with open(cache, "wb") as f:
        f.write(r.content)
    if sleep > 0:
        time.sleep(sleep)
    return r.content, False


def tile_to_lonlat(px, py, bounds, extent):
    """MVT tile-local (px,py) -> lon/lat.

    mapbox_vector_tile decodes geometry Y-UP (origin bottom-left), so latitude maps
    from `south` upward -- NOT `north` downward. Verified against a known image id:
    y-up recovers the true lat to 6 decimals; y-down is off by ~a full tile height.
    Longitude is linear west->east. (Web-Mercator lat nonlinearity is sub-metre at
    z14, so linear interpolation here is exact enough.)
    """
    lon = bounds.west + (px / extent) * (bounds.east - bounds.west)
    lat = bounds.south + (py / extent) * (bounds.north - bounds.south)
    return lon, lat


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token", default=os.environ.get("MAPILLARY_TOKEN"))
    # Region (choose ONE):
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"))
    ap.add_argument("--center", nargs=2, type=float, metavar=("LAT", "LON"))
    ap.add_argument("--radius_m", type=float, default=150.0)
    ap.add_argument("--tiles", nargs="+", help="LoD2 tile .gml path(s); region = their union bbox.")
    # Discovery params:
    ap.add_argument("--zoom", type=int, default=14, help="Vector-tile zoom (14 = image layer).")
    ap.add_argument("--out", required=True, help="Output folder for panos.csv.")
    ap.add_argument("--cache_dir", default=None, help="MVT cache (default <out>/mvt_cache).")
    ap.add_argument("--sleep", type=float, default=0.5, help="Seconds between NETWORK fetches.")
    ap.add_argument("--max_tiles", type=int, default=60,
                    help="Refuse to run if the region needs more than this many tiles.")
    ap.add_argument("--keep_flat", action="store_true",
                    help="Also record flat (non-pano) images. Default: panos only.")
    args = ap.parse_args()

    if not args.token:
        ap.error("No token. Pass --token or set MAPILLARY_TOKEN.")
    if args.bbox:
        west, south, east, north = args.bbox
    elif args.center:
        west, south, east, north = bbox_from_center(args.center[0], args.center[1], args.radius_m)
    elif args.tiles:
        west, south, east, north = bbox_from_tiles(args.tiles)
    else:
        ap.error("Specify a region: --bbox, --center LAT LON [--radius_m], or --tiles ...")

    tile_list = list(mercantile.tiles(west, south, east, north, zooms=[args.zoom]))
    print(f"region lon/lat: ({west:.5f},{south:.5f}) -> ({east:.5f},{north:.5f})")
    print(f"zoom {args.zoom}: {len(tile_list)} vector tiles to cover it")
    if len(tile_list) > args.max_tiles:
        raise SystemExit(f"REFUSING: {len(tile_list)} tiles > --max_tiles {args.max_tiles}. "
                         f"Shrink the region or raise --max_tiles deliberately.")

    os.makedirs(args.out, exist_ok=True)
    cache_dir = args.cache_dir or os.path.join(args.out, "mvt_cache")
    os.makedirs(cache_dir, exist_ok=True)

    rows = {}
    n_fetched = n_cached = 0
    for i, t in enumerate(tile_list, 1):
        raw, cached = fetch_tile(t.z, t.x, t.y, args.token, cache_dir, args.sleep)
        n_cached += cached
        n_fetched += (not cached)
        dec = mvt.decode(raw)
        img = dec.get("image")
        if not img:
            continue
        bounds = mercantile.bounds(t)
        extent = img["extent"]
        n_pano_tile = 0
        for f in img["features"]:
            p = f["properties"]
            is_pano = bool(p.get("is_pano"))
            if not is_pano and not args.keep_flat:
                continue
            px, py = f["geometry"]["coordinates"]
            lon, lat = tile_to_lonlat(px, py, bounds, extent)
            pid = p.get("id")
            rows[pid] = {
                "pid": pid, "lon": round(lon, 7), "lat": round(lat, 7),
                "compass_angle": p.get("compass_angle"),
                "captured_at": p.get("captured_at"),
                "sequence_id": p.get("sequence_id"),
                "quality_score": p.get("quality_score"),
                "is_pano": is_pano, "z": t.z, "x": t.x, "y": t.y,
            }
            n_pano_tile += is_pano
        tag = "cache" if cached else "net"
        print(f"  [{i}/{len(tile_list)}] {t.z}/{t.x}/{t.y} ({tag}): "
              f"{len(img['features'])} imgs, +{n_pano_tile} panos")

    csv_path = os.path.join(args.out, "panos.csv")
    fields = ["pid", "lon", "lat", "compass_angle", "captured_at",
              "sequence_id", "quality_score", "is_pano", "z", "x", "y"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows.values():
            w.writerow(r)

    n_pano = sum(1 for r in rows.values() if r["is_pano"])
    print(f"\nDone. network fetches={n_fetched}, cache hits={n_cached}")
    print(f"unique images={len(rows)}  (panos={n_pano})")
    print(f"-> {csv_path}")
    if n_pano == 0:
        print("No 360 panoramas in this region (flat-only or no coverage).")


if __name__ == "__main__":
    main()

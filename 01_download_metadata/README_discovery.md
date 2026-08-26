# Pano-first coverage discovery (ban-safe)

Goal: find LoD2 buildings in `HAMBURG_LOD2` that have Mapillary 360 coverage, without
tripping Mapillary rate limits. Two steps: discover panos via **vector tiles** (the
only step that touches the network), then match them to buildings **locally**.

## Why this is ban-safe

- The Graph `/images` API has **no camera_type filter**, so a dense urban bbox
  returns ~50k mostly-flat images across ~30 paginated requests. That is the fast
  road to a ban.
- `discover_panos_mvt.py` instead reads the **`mly1_public` vector tiles** (the tiles
  that draw Mapillary's green coverage lines): **one compact request per ~1.5 km
  map tile**, each `image`-layer point already tagged `is_pano`. A 1 km² area = ~4
  requests. Tiles are **cached to disk**, so re-runs cost **0** requests; `--sleep`
  throttles fetches; `--max_tiles` refuses an accidentally huge region.
- `match_panos_to_buildings.py` makes **zero** API calls — pure local geometry.

## Step 1 — discover panos (network, cached)

```bash
# by LoD2 tile(s): region = union bbox of the named tiles
python discover_panos_mvt.py --token "$MAPILLARY_TOKEN" \
  --tiles /path/HAMBURG_LOD2/LoD2_32_566_5932_1_HH.gml \
  --out data/output/01_download_metadata/discover_566_5932
# or --bbox MINLON MINLAT MAXLON MAXLAT   |   --center LAT LON --radius_m 150
```
Writes `<out>/panos.csv` (pid, lon, lat, compass_angle, sequence_id, is_pano, z/x/y)
and caches raw tiles in `<out>/mvt_cache/`.

Example: one 1 km² tile → 4 vector-tile requests → 1286 panos.

## Step 2 — match panos to buildings (0 API)

```bash
python match_panos_to_buildings.py \
  --panos data/output/01_download_metadata/discover_566_5932/panos.csv \
  --lod2_dir /path/HAMBURG_LOD2 \
  --out data/output/01_download_metadata/discover_566_5932 \
  --max_dist 25 --min_panos 3
```
Parses only the LoD2 tiles overlapping the pano extent, then writes
`<out>/candidates.csv`, one row per building with >= `--min_panos` panos within
`--max_dist` m, sorted by pano count:
`building_id, tile_file, centroid_lon, centroid_lat, n_panos, nearest_m, pano_pids`.

Example: 1286 panos vs 13 tiles (4249 buildings) → 221 candidates
(34 with 20+ panos). The already-tested `DEHHALKA4Pz000Bp` shows up with 13 panos.

## Step 3 — process a chosen candidate (targeted; small API)

1. Split its tile to get the single-building GML:
   ```bash
   python ../../split_citygml.py   # or import split_citygml(tile_file, out_dir)
   ```
   Take `building_<building_id>.gml`.
2. Download its panos (reuses cache; only this small bbox hits the API):
   ```bash
   python download_metadata_mapillary.py --token "$MAPILLARY_TOKEN" \
     --center <centroid_lat> <centroid_lon> --radius_m 90 --out <metadata_dir>
   ```
3. Run stages 02 -> 08 as usual.

## Rate-limit etiquette

- Discover a region ONCE; the cache serves every re-run.
- Keep `--sleep` >= 0.3 s and grow regions gradually (raise `--max_tiles` on purpose).
- Do bulk discovery in modest batches rather than the whole city at once.

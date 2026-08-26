# download_metadata_mapillary.py

Stage-01 **alternative** to `download_metadata.py`. Sources 360-degree panoramas
from **Mapillary** instead of Google Street View (the `streetlevel` GSV path is
currently broken). Produces the same data contract the rest of the pipeline needs:
`<pid>.jpg` panoramas + a metadata CSV with `pid, lat, lng, heading, degree`.

## Feasibility (confirmed)

Yes -- Mapillary 360 panoramas can be downloaded via the Graph API v4
(`https://graph.mapillary.com/images`). The only requirement is a **free access
token**. Verified the endpoint is reachable and returns the documented shape.

Caveat: Mapillary hosts both **flat (perspective)** and **spherical
(equirectangular)** images. The rectifier can only use equirectangular panos, so
the script filters to `camera_type in {spherical, equirectangular}` by default.
Some streets have only flat coverage -- the script warns when a bbox yields zero
panos.

## Get a token (one-time, user must do this)

1. Sign in at https://www.mapillary.com and open **Dashboard -> Developers**.
2. Register an application; copy the **Client token** (starts with `MLY|...`).
3. Pass it as `--token` or set `MAPILLARY_TOKEN`. The script never stores it.

## Install

```bash
pip install requests   # already present in the D:\Texture2LoD3\test venv
```

## Usage

By centre + radius (simplest -- point at the target building):
```bash
python download_metadata_mapillary.py \
  --token "MLY|xxxx|yyyy" \
  --center 53.5407 10.0079 --radius_m 60 \
  --location "Hamburg, Germany" \
  --out data/output/01_download_metadata/metadata_<ID>
```

By explicit bounding box:
```bash
python download_metadata_mapillary.py --token "$MAPILLARY_TOKEN" \
  --bbox 10.0069 53.5401 10.0089 53.5412 --out <dir>
```

Outputs into `--out`:
- `<pid>.jpg` -- one equirectangular panorama per Mapillary image id.
- `mapillary_metadata.csv` -- columns `index,pid,lat,lng,heading,degree,date,location,camera_type`
  (`heading` in radians, `degree` in degrees CW from North -- both consumed downstream).

## Wiring into the pipeline

Feed the outputs to stage 02 / 03 exactly like the GSV metadata:
- stage 02 `run_geofov.py`: point `meta_csv` at `mapillary_metadata.csv`.
- stage 03 `model_guided_rectifier.py`: `--pano_dir <that folder> --meta <csv>`.

## Key options

- `--radius_m` (default 60) -- half-size of the square around `--center`.
- `--limit N` -- cap downloads (0 = all in bbox).
- `--start_date` / `--end_date` -- ISO date filters on capture time.
- `--image_field` -- `thumb_original_url` (full res, default) or `thumb_2048_url`.
- `--metadata_only` -- write the CSV without downloading images (scout an area first).
- `--allow_flat` -- also keep flat images (NOT usable by the rectifier; for inspection).
- `--heading_offset DEG` -- added to every `compass_angle`. **Empirical fix**: the
  pipeline assumes the pano's centre column points at `degree` (CW from North). If
  rectified tiles come out horizontally rotated, add an offset and re-run -- no code
  change. Verify with the stage-03 rectify overlay / stage-02 calibration.

## Notes / gotchas

- Coordinates: the script prefers `computed_geometry` (SfM-refined) over raw GPS
  `geometry`, and `computed_compass_angle` over `compass_angle`, when present.
- `--out` re-runs are resumable: existing `<pid>.jpg` files are skipped.
- Mapillary panos vary in resolution and quality between contributors; expect more
  variance than GSV. The wide-single-best-view recipe (`--fuse_mode single`) already
  picks the best camera, so mixed quality is tolerated.

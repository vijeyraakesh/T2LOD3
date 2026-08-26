# T2LOD3 — Street-View → CityGML LoD3 facade pipeline

Reorganized, final-pipeline-only layout of the Texture2LoD3 work. Produces a clean,
fronto-parallel texture of **only the target building's facade** from Google Street
View panoramas + LoD2 CityGML, maps it onto the LoD2 wall, extracts window openings,
and exports **CityGML LoD3** with the windows cut as interior-ring holes.

This folder contains **only the scripts on the chosen path** (see
`../FACADE_ISOLATION_RETROSPECTIVE.md` for the full history, the approaches that were
tried and dropped, and the per-stage rationale). Nothing here was moved — every file
is a copy; the original `01_..07_` folders and `D:\sam3\sam3` are untouched.

---

## Two virtual environments (important)

Different stages need different torch/CUDA stacks. Always call the venv interpreter
explicitly (base system Python has no torch; there is no conda).

| Stages | Interpreter | Stack |
|---|---|---|
| 01, 02, 03, 05, 07, 08 (rectify, obj, texturing, export) | `D:\Texture2LoD3\test\Scripts\python.exe` | py3.12, torch 2.6.0+cu124 |
| **04, 06** (SAM3 facade isolation, RF-DETR windows) | `D:\sam3\test\Scripts\python.exe` | py3.12, torch 2.10.0+cu128, `sam3`, `rfdetr` |

Gotchas:
- The `04`/`06` scripts `import sam3` / `import rfdetr`, which are **editable-installed**
  in the `D:\sam3\test` venv, so they run from **any** cwd as long as that venv's
  python is used. You no longer need to `cd D:\sam3\sam3` first.
- SAM3 needs `torch.autocast("cuda", dtype=torch.bfloat16)` (set at the top of each
  SAM3 script), resizes input to 1008×1008 internally, and its checkpoint
  (`facebook/sam3`, HF-gated) must be cached at
  `~/.cache/huggingface/hub/models--facebook--sam3`.
- SAM3 **image** inference needs **~4.56 GB** — more than the 4 GB RTX 3050. Windows
  sysmem-fallback sometimes rescues it; the door path (§7) currently OOMs. Windows
  (RF-DETR) fit easily (~0.5 GB).
- Windows console: `set PYTHONIOENCODING=utf-8 PYTHONUTF8=1` or `rich`/progress bars
  crash on cp1252.

---

## Stages (data flow)

```
01 download_metadata   panos + metadata (Street View)
02 run_geofov_cal      geo-referenced FOV calibration  -> geofov.csv
        │
        ▼  (image track)                     (geometry track)
03 rectify             wide single-best-view   05 extract_obj   LoD2 GML ->
   orthographic tile  -> _facade_rectified.jpg,   WallSurface / roof / ground OBJs
                          _frame.json
04 isolate_facade      SAM3 "facade" + gated
   registration + vspan occluder fit
   -> target_facade_crop.jpg, target_mask.png
06 extract_openings    RF-DETR windows on the crop
   -> windows_polys.json
        │                         │
        └────────────┬────────────┘
                     ▼
07 texture_wall        map crop onto the LoD2-outline wall mesh (--wall_shape lod2),
                       project + regularize windows onto the wall
                       -> textured OBJ/MTL, <id>_<wall>_openings.json
                     ▼
08 export_citygml      CityGML 1.0 LoD3: textured WallSurface with window
                       interior-ring holes + bldg:Window openings + roof + ground
```

Steps **01** and **02** are unchanged from the original pipeline. Everything from
**03** on was significantly reworked (single-view rectification, SAM3 isolation,
flat wall texturing, LoD3 openings, argparse export).

---

## Folder contents

- **01_download_metadata/** — `download_metadata.py` (unchanged).
- **02_run_geofov_cal/** — `run_geofov.py`, `geofov_utils.py` (unchanged).
- **03_rectify/** — `model_guided_rectifier.py` (default `--fuse_mode single`;
  `--max_grazing` exposed; `mosaic_fuse` kept as an option, off-path).
- **04_isolate_facade/**
  - `project_building_outline.py` — projects the LoD2 wall rectangle into the tile,
    writes `<id>_target_mask.png` + `<id>_outline.json` (the extent gate).
  - `extract_target_facade_sam3.py` — **primary extractor**: SAM3 facade instances →
    geometry-gated target select → `--fit vspan` occluder preservation →
    `--register` outline offset fix → `target_facade_{mask,texture,crop}` + overlays.
  - `facade_register.py` — shared `boundary_energy` + gated `estimate_shift`.
  - `diagnostics/` — `register_outline.py` (registration diagnostic + E(x) curve),
    `debug_facade_instances.py` (all-SAM3-instances colour map + selection metrics),
    `test_facade.py` (SAM3 probe).
- **05_extract_obj/** — `CityGML2OBJs.py` (+ modules): third-party LoD2 GML → OBJ
  converter. Run to produce the `-WallSurface.obj`, roof, and ground OBJs.
- **06_extract_openings/** — `extract_windows_rfdetr.py` — fine-tuned RF-DETR-Seg-Nano
  (`window` class) on the isolated crop → `windows_{mask,overlay}.png`,
  `windows_polys.json`.
- **07_texture_wall/**
  - `run_3D_texturing_flat.py` — flatten each visible LoD2 wall to its dominant plane
    and texture it. `--wall_shape lod2` (default) builds the wall from the LoD2
    outline (metric `--wall_simplify` in metres) so it coincides with the roof;
    `--wall_tex` drops the SAM3 crop on (crop→resize→deskew); `--only_provided`
    textures just the front wall.
  - `project_openings_to_wall.py` — replays the texturer's crop→resize→deskew→UV→3D
    chain to project windows onto the wall; `--regularize --grid_snap` → perfect,
    disjoint, grid-aligned rectangles.
  - `diagnostics/debug_wall_mesh.py` — CPU wireframe (`--mode wire`) + wall-face
    black-fraction (`--mode black`) checks; no GPU needed.
- **08_export_citygml/** — `final_export_citygml.py` — argparse-driven CityGML 1.0
  LoD3 export; `--cut_holes` emits the WallSurface as one polygon with window
  interior rings + `bldg:Window` openings (matches the reference GML structure).

---

## End-to-end recipe (per building; adjust paths/IDs)

```bash
# venv A = D:\Texture2LoD3\test\Scripts\python.exe
# venv B = D:\sam3\test\Scripts\python.exe

# 03) WIDE single-best-view rectification            [venv A]
python 03_rectify/model_guided_rectifier.py \
  --gml <building.gml> --pano_dir <panos> --meta <geofov.csv> \
  --building_id <ID> --out <rect_dir> \
  --fuse_mode single --margin_frac 1.0 --max_grazing 88 --max_cam_dist 120 --no_debug

# 04a) outline / target_mask                          [venv A]
python 04_isolate_facade/project_building_outline.py \
  --tile <rect_dir>/<ID>_facade_rectified.jpg --frame <rect_dir>/<ID>_frame.json \
  --out <rect_dir>

# 04b) SAM3 facade isolation (writes target_facade_crop.jpg)   [venv B]
python 04_isolate_facade/extract_target_facade_sam3.py \
  --tile <rect_dir>/<ID>_facade_rectified.jpg \
  --outline <rect_dir>/<ID>_target_mask.png --frame <rect_dir>/<ID>_frame.json \
  --out <iso_dir> --prompt facade "building facade" --fit vspan --register

# 05) LoD2 GML -> OBJs (WallSurface / roof / ground)  [venv A]
python 05_extract_obj/CityGML2OBJs.py -i <gml_dir> -o <obj_dir>   # see instructions.md

# 06) window extraction on the isolated crop          [venv B]
python 06_extract_openings/extract_windows_rfdetr.py \
  --image <iso_dir>/target_facade_crop.jpg --out <iso_dir>

# 07a) texture the front wall from the crop           [venv A]
python 07_texture_wall/run_3D_texturing_flat.py \
  --obj <ID>-WallSurface.obj --meta <geofov.csv> --pano_dir <panos> \
  --building_id <ID> --out <tex_dir> --only_provided \
  --wall_tex <front>=<iso_dir>/target_facade_crop.jpg
#   (front wall name is printed by the script; MSH=east, 4959322=north)

# 07b) project + regularize windows onto the wall     [venv A]
python 07_texture_wall/project_openings_to_wall.py \
  --crop <iso_dir>/target_facade_crop.jpg --polys <iso_dir>/windows_polys.json \
  --frame <tex_dir>/<ID>_<front>_frame.json --regularize --grid_snap --out <tex_dir>

# 08) export CityGML LoD3 with window holes           [venv A]
python 08_export_citygml/final_export_citygml.py \
  --wall_obj <tex_dir>/<textured_mesh>.obj --wall_tex <tex_dir>/<front>_rectified.jpg \
  --roof_obj <roof>.obj --ground_obj <ground>.obj \
  --openings <tex_dir>/<ID>_<front>_openings.json --cut_holes \
  --out <out>/<ID>_building_lod3_openings.gml
```

Validated on **DEHHALKAJ0000pOA (MSH, standalone glass)** and **4959322 (DEBY_LOD2,
attached masonry)** — see the retrospective §9 and §13–18.

---

## Not copied here (still available in the original tree)

Superseded / off-path, kept only in `D:\Texture2LoD3\04_run_tex_extraction` and
`06_run_3D_texturing`:
- SemanticSAM+CLIP subtractive extractor (`extract_target_building.py`) — superseded
  by SAM3.
- Per-triangle raycast texturing (`run_3D_texturing.py`, `texturing_utils.py`) —
  superseded by the flat variant.
- `mosaic_fuse` multi-camera stitching — kept as a rectifier option, not on the path.
- Legacy calibration/GT helpers (`calibrate_projection.py`, `generate_gt_masks.py`,
  `test_pair_alignment.py`, `crop_facade_to_wall.py`).

## Doors — deferred

Window openings are integrated; **doors are not** — SAM3's door path needs ~4.56 GB
and OOMs on the 4 GB GPU, and RF-DETR's own `door` class finds none (domain shift).
Revisit via CPU-SAM3 or a larger GPU. See retrospective §18.

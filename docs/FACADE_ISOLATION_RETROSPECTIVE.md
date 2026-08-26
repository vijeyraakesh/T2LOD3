# Facade Isolation & Rectification — Session Retrospective

Goal that this session converged on: **produce a clean, fronto-parallel texture of
ONLY the target building's facade** from Google Street View panoramas + LoD2
CityGML, robust enough to run city-wide, ready to be mapped onto the CityGML wall
surfaces (LoD3).

We started by trying to fix multi-camera stitching, abandoned that, and ended on a
**single-best-view wide rectification → SAM3 open-vocabulary facade segmentation →
geometry-gated target selection → geometric occluder preservation** pipeline.

This document records every approach tried, what worked, what failed, what we kept,
and what still needs doing.

---

## 0. Environments (important — two separate venvs)

| Purpose | Interpreter | Stack |
|---|---|---|
| Rectifier, outline, SemanticSAM/CLIP (stage 04 legacy) | `D:\Texture2LoD3\test\Scripts\python.exe` | Python 3.12.10, torch **2.6.0+cu124**, CUDA, `clip`, `semantic_sam` |
| **SAM3** (the winning segmenter) | `D:\sam3\test\Scripts\python.exe` | Python 3.12.10, torch **2.10.0+cu128**, CUDA (RTX 3050 4 GB), `sam3` |

Notes / gotchas discovered:
- The base system Python (`Python312` on PATH) has **no torch** — always call the
  venv interpreter explicitly. There is no conda; do not rely on `activate` in
  one-shot shells.
- **`semantic_sam`** must be imported from a cwd that does *not* contain a
  `semantic_sam/` folder (there's an outer folder shadowing the nested package);
  run from `04_run_tex_extraction`. `build_semantic_sam` then loads `configs/...`
  **relative to cwd**, so the extractor `chdir`s to the repo root after import.
- **SAM3** requires `torch.autocast("cuda", dtype=torch.bfloat16).__enter__()` at
  the top of the script (fused ViT MLP kernel is bf16-only), resizes input to a
  fixed **1008×1008** internally, and its checkpoint (`facebook/sam3`) is HF-gated
  but already cached at `~/.cache/huggingface/hub/models--facebook--sam3`.
- Windows console: set `PYTHONIOENCODING=utf-8 PYTHONUTF8=1` or `rich`/progress
  bars crash on cp1252.
- The Hamburg generalization work (§20–§26) added `requests`, `mapbox_vector_tile`,
  `mercantile` to the `Texture2LoD3\test` venv (Mapillary download + vector-tile
  discovery). Whole-Hamburg LoD2 tiles live in `D:\Texture2LoD3-main\data\HAMBURG_LOD2\`
  (CityGML 1.0); `D:\Texture2LoD3-main\split_citygml.py` splits a tile into buildings.

---

## 1. Pipeline as found (7 numbered stages)

`01_download_metadata` → `02_run_geofov_cal` → `03_gen_rectified_tile` →
`04_run_tex_extraction` → `05_run_obj_extraction` → `06_run_3D_texturing` →
`07_final_export_citygml`.

Key finding on arrival: two **competing** texturing philosophies coexist —
stage 03's flat/rectified approach and stage 06's per-triangle raycast approach —
and `07_final_export_citygml.py` is wired to **stage 06's** output paths, not the
stage 03 output actually being iterated on. (Flagged; not yet reconciled — see §9.)

---

## 2. Parallax stitching (multi-camera fusion) — TRIED, then ABANDONED

**Problem:** `model_guided_rectifier.py`'s multi-camera fusion produced unusable
stitched facades on the MSH glass building — text doubled/tripled ("MSH",
"DAT 3", "Hamburger Sparkasse"), mullions smeared, plus vertical tonal banding.

**Root cause (confirmed empirically):** the facade grid is a flat **plane**, but
real facades have depth (recesses, cantilever, and — worst — **glass that reflects
the sky**, which is view-dependent). Any *per-pixel blend of >1 camera* doubles
off-plane features. A single camera layer (e.g. `pgoD0…`) already covered the
whole MSH facade cleanly → **the fusion was actively destroying a good image.**

**What we built anyway (`mosaic_fuse` in `model_guided_rectifier.py`):** a
discrete-label mosaic to replace per-pixel blending —
- exposure compensation (per-camera gain to the median) → kills banding;
- **global** quality normalization (close/frontal beats oblique) — a per-camera
  norm was a bug that let oblique cameras win;
- **consensus-gated** occluder cost (only penalize a camera where ≥2 others agree
  on the facade colour) so glass reflections aren't mistaken for occluders;
- **reference anchoring** (best camera wins unless invalid/occluded) → few seams;
- **safe patching** (a patch may only come from a facade *inlier*) so patches
  can't introduce sky/reflection blobs;
- **mask-aware (normalized) smoothing** so the invalid-cost sentinel doesn't bleed
  across coverage edges;
- feathered single-source compositing (blend only in a thin seam band).

**Result:** doubling and banding were fixed, and on masonry (4959322) it was fine,
but on the **glass** MSH building it still left residual artifacts (a tan
cantilever-soffit blob, faint sky blobs). Fundamentally, "remove sky but keep
sky-reflecting glass" is ill-posed.

**Decision (user):** **drop stitching entirely.** `mosaic`/`median`/`feather`
modes remain in the code as options, but the default is now **`single`**
(best-view). `mosaic_fuse` is kept but not used in the chosen path.

**Lesson:** on deep/glass facades, don't blend cameras. One clean exposure beats a
fused one; multi-camera value (occluder removal) is better handled downstream.

---

## 3. Pivot: best-view + isolate the target building

New plan: use the **single best-view** rectified tile, then **segment out only the
target building's facade** (remove sky, street, neighbours, occluders).

Design agreed with the user: **segmentation defines the top/bottom/occluder
boundaries; a projected geometric outline defines LEFT/RIGHT** (the only separator
for attached identical neighbours).

---

## 4. Stage A — project the building outline into the tile (KEPT)

**`03_gen_rectified_tile/project_building_outline.py` (new).** The tile is
model-guided, so the wall occupies an exactly known rectangle in (arc-length `u`,
height `z`) space. Reads `<id>_frame.json`, draws calibrate-style dots (red
corners / yellow base / blue top / green box), and writes `<id>_target_mask.png`
(the extent gate) + `<id>_outline.json`.

- **Rectangle** from `frame.json` is the default and the right choice.
- `--gml` true-silhouette (projecting the actual wall polygons) is **noisy** on
  detailed models (MSH has 25 wall surfaces at different depths) → not used.

**Results:** MSH — outline lands exactly on the building corners. 4959322 —
revealed a **~6 m horizontal offset** (LoD2-footprint-vs-image registration error).
The overlay's real value: it *shows* alignment.

---

## 5. Stage B v1 — SemanticSAM + CLIP subtractive (TRIED, SUPERSEDED)

**`04_run_tex_extraction/extract_target_building.py` (new).** Whole-tile SemanticSAM
auto-masks, CLIP-classify each, **subtractive**: `target = outline ∩ coverage −
(non-building segments)`.

Findings:
- **CLIP softmax over many classes gives tiny probabilities (~0.1)** — absolute
  thresholds fail; a **group comparison** (best non-building vs best building
  class) is required.
- On the **glass** building this still struggled: bright facade panels read as
  "cloud", blue sky reads as "glass facade". Aggressive removal skeletonized the
  facade; conservative removal left sky.
- **Sky flood-fill** (colour + connected-to-top) *ate the sky-reflecting glass*
  (it connects to the sky). Made **opt-in** (`--remove-sky`, good for masonry, bad
  for glass). Realization: **background sky left inside the box is harmless** — the
  wall polygons never sample above the roofline.

**Verdict:** usable but messy and glass-fragile. **Superseded by SAM3 (§6).** Kept
in the repo for reference.

---

## 6. Stage B final — SAM3 open-vocabulary facade segmentation (KEPT — THE WINNER)

SAM3 = Meta "Segment Anything with Concepts": give it a **noun phrase** and it
detects+segments all matching instances.

**Probe (`D:\sam3\sam3\test_facade.py`, new):** prompt `"facade"` on the MSH tile →
**3 clean, separate instances**: target facade (score 0.92), right neighbour
(0.89), background building (0.80). SAM3 **excludes sky by construction**, gives a
**precise roofline silhouette**, keeps glass+reflections, and **separates
neighbours** — even attached ones, by appearance.

**Extractor (`D:\sam3\sam3\extract_target_facade_sam3.py`, new — the deliverable):**
1. SAM3 `"facade"` / `"building facade"` → instance masks.
2. **Select the target** instance(s) by overlap with `target_mask.png`.
3. **Preserve occluders** geometrically (see §7).
4. Emit `target_facade_mask.png`, `target_facade_texture.jpg` (black bg),
   `target_facade_texture.png` (alpha), and an overlay.

**Why it wins over §2/§5:** SAM3's concept mask already excludes sky/street and
separates neighbours, so we never fight glass-reflected sky or bright-panel false
positives. Geometry only has to pick *which* instance is ours.

---

## 7. Occluder handling — prompts → GEOMETRIC FIT (KEPT: `--fit vspan`)

SAM3's facade mask has holes where trees/poles/people occlude the facade. The user
wanted those **preserved** (a black hole discards more facade info than keeping the
occluded pixels).

Approaches tried, in order:
1. **`--fill-occluders`** — fill facade-*enclosed* holes (flood-fill background from
   the border). Fixes the lamppost gap; **misses base trees/people** that touch the
   street (not enclosed). Kept as a composable flag.
2. **`--preserve-occluders`** — SAM3-detect `tree/person/street lamp/pole/bicycle/
   umbrella` and keep instances inside the outline that touch the facade. Worked
   (base trees/people/lamp preserved; atrium void correctly *not* added since it's
   none of those classes). **But prompt-bound → won't generalize** (user's point:
   next panorama has buses, scaffolding, flags…).
3. **`--fit {quad,hull,vspan}` — GEOMETRIC, class-agnostic (KEPT).** The facade is a
   near-convex region; anything occluding it is a hole/notch inside it, so filling
   the fitted shape preserves *any* occluder without naming it.
   - `quad` (min-area rect) and `hull` (convex hull) work but **re-add sky at
     stepped rooflines** (+294k / +194k px on MSH).
   - **`vspan`** (per-column fill from top→bottom facade pixel) **respects the
     roofline** (+95k px) and preserves all occluders. **This is the recommended
     default.** Intersected with the outline so it can't bulge into a neighbour.

---

## 8. Target-instance selection & the wide-view breakthrough

**Selection criteria (in `extract_target_facade_sam3.py`):** keep a SAM3 instance
iff `inside-frac ≥ 0.5` (most of the instance is inside the outline) **AND**
`covers-outline ≥ 0.15` (the instance covers a meaningful part of the outline).

- `inside-frac` alone **failed** on 4959322: the ~6 m offset outline covered 88 %
  of the *small ochre neighbour*, so it was wrongly kept.
- Adding **`covers-outline`** fixed it **without fixing the registration**: target
  covers 76 % of the outline, neighbour only 13 %. Robust to the offset.

**Wide rectification (the key input improvement):**
- A tight (10 % margin) crop constrains SAM3's context and ties it to the
  (sometimes offset) crop. Widening the **orthographic** rectification gives SAM3
  the whole scene while staying **metric** (same facade-plane frame, same 40 px/m —
  texturing back is unchanged).
- `--margin_frac 0.5–1.0` + relaxed grazing (**`--max_grazing`, newly exposed**,
  set ~88) lets a **single close camera cover the full wide view at 100 %** — no
  fusion needed.
- **MSH wide:** cleaner segmentation, neighbour decisively excluded
  (covers 0.57 vs 0.04).
- **4959322:** wide + **fusion** reintroduced sky smudges → rejected. Wide +
  **single best-view** (dfw7, grazing 88, margin 1.0) → **100 % coverage, clean,
  no stitching**, good calibration alignment; SAM3 then isolates the target parcel
  correctly (clipped to the LoD2 width — the only separator for the same-style
  attached parcel on the right).

**Lesson:** widen the *orthographic* view (don't switch to perspective — that
re-introduces keystone on tall near buildings; don't fuse — that re-introduces
smudges). Relaxing the grazing cull is what makes one camera fill the wide view.

---

## 9. FINAL PIPELINE WE STICK WITH

All **single-view, no stitching.** Commands (adjust paths per building):

```bash
# 1) WIDE single-best-view rectification  (Texture2LoD3\test venv)
python 03_gen_rectified_tile/model_guided_rectifier.py \
  --gml <building.gml> --pano_dir <panos> --meta <geofov.csv> \
  --building_id <ID> --out <dir> \
  --fuse_mode single --margin_frac 1.0 --max_grazing 88 --max_cam_dist 120 --no_debug

# 2) Outline / calibrated dots + target_mask.png
python 03_gen_rectified_tile/project_building_outline.py \
  --tile <dir>/<ID>_facade_rectified.jpg --frame <dir>/<ID>_frame.json --out <dir>

# 3) SAM3 target-facade isolation  (D:\sam3\test venv, run from D:\sam3\sam3)
#    --register corrects the LoD2 outline offset (gated; safe no-op on standalone)
python extract_target_facade_sam3.py \
  --tile <dir>/<ID>_facade_rectified.jpg --outline <dir>/<ID>_target_mask.png \
  --frame <dir>/<ID>_frame.json \
  --out <out> --prompt facade "building facade" --fit vspan --register
```

Validated on:
| Building | Type | Result |
|---|---|---|
| **DEHHALKAJ0000pOA (MSH)** | standalone glass | clean — precise silhouette, neighbours out, glass kept, occluders preserved |
| **4959322 (DEBY_LOD2)** | attached masonry | clean — ochre + right same-style parcel out (LoD2 width), occluders preserved |

Key files (final):
- `03_gen_rectified_tile/model_guided_rectifier.py` — modified: `fuse_mode` (default
  `single`), `mosaic_fuse` (option), `--max_grazing` exposed.
- `03_gen_rectified_tile/project_building_outline.py` — new.
- `D:\sam3\sam3\extract_target_facade_sam3.py` — new (**primary extractor**).
- `D:\sam3\sam3\test_facade.py` — new (SAM3 probe).
- `04_run_tex_extraction/extract_target_building.py` — new (SemanticSAM, superseded).

Persisted outputs:
- `data/pipeline_output/04_run_tex_extraction/target_MSH_sam3/` and `…_sam3_wide/`
- `data/pipeline_output/04_run_tex_extraction/target_4959322_sam3_wide/`
- `data/pipeline_output/03_gen_rectified_tile/4959322_full_wide/`

---

## 10. Parameter reference (final extractor)

- `--prompt` — SAM3 phrases (default `facade`, `building facade`).
- `--conf 0.4` — min SAM3 instance score.
- `--inside-frac 0.5` — min fraction of instance inside the outline.
- `--outline-frac 0.15` — min fraction of outline the instance must cover (offset-robust).
- `--fit {none,quad,hull,vspan}` — occluder preservation; **`vspan`** recommended.
- `--fill-occluders`, `--preserve-occluders`, `--occluder-prompts` — legacy/composable
  occluder handling (superseded by `--fit`).
- `--register` — correct the LoD2 outline's horizontal offset (1-DOF, gated). Needs
  `--frame <id>_frame.json` for `px_per_m`. Tunables: `--reg-range-m 10`,
  `--reg-w-img 0.3`, `--reg-lambda 0.008`, `--reg-max-res-m 2.5` (gate tolerance).
  Recommended ON — it is a safe no-op when it can't anchor both edges.

Rectifier: `--fuse_mode single`, `--margin_frac 1.0`, `--max_grazing 88`,
`--max_cam_dist 120`.

---

## 11. WHAT STILL NEEDS TO BE DONE

1. **Stage C — texture the wall surfaces.** ~~Map `target_facade_texture.png`…~~
   **DONE (flat variant) — see §14.** `run_3D_texturing_flat.py --wall_tex` maps
   the extracted `target_facade_quad.jpg` onto the flattened LoD2 wall quad by
   absolute-(u,z) resample (run on `-WallSurface.obj` + `--only_provided`). Export
   wired (item 2 done). Remaining gap: top-cornice black band (item 5).
2. **Reconcile the export wiring.** ~~`final_export_citygml.py` points at stage 06…~~
   **DONE — see §14.** Now argparse-driven, fed the flat `wall_obj` + front texture
   + roof + ground; `clean_uv_bleed` off; jpeg mime. Exported LoD3 GML for both.
3. **Occluder inpainting (optional, "best of both").** Instead of *preserving* the
   occluder pixels (`--fit vspan`), *inpaint* the facade behind them (cv2 Telea, or
   pull from another camera layer) → clean facade **and** full area.
4. **Outline registration for attached buildings.** ~~`covers-outline` already makes
   selection robust to the ~6 m offset, but a horizontal registration nudge…~~
   **DONE — see §13.** `--register` on the extractor now corrects the offset
   (4959322: +4.97 m, yellow neighbour contamination removed) and is gated so it
   is a safe no-op on standalone buildings (MSH: applied=False, kept raw).
5. **Top-cornice / wall-height mismatch.** ~~On 4959322 the outline `zmax` sits
   slightly below the visible roofline…~~ **DONE — re-diagnosed & fixed, see §15.**
   Empirically 4959322 is already perfect (SAM3 facade top 531.91 ≈ LoD2 wall zmax
   531.89). The real issue was MSH: its LoD2 wall `zmax`=37.8 m is ~6.4 m ABOVE the
   real building (SAM3 facade top 31.4 m; MSH's LoD2 is known-bad, §13), so the
   metric-resampled quad left a 6.4 m black band at the top. Fixed by switching to
   a generic **tight-crop → resize-to-wall** texture path (§15).
6. **Generalization sweep.** ~~Run the full chain on more buildings…~~ **DONE
   (rectification tier) — see §20–§26.** Cold-start Hamburg run: Mapillary panos
   (§20) + ban-safe vector-tile discovery (§21) → 631 candidates in an 8×8 km
   district; the ≥30-pano cut = **41/41 buildings rectified at clean 100% frontal
   coverage** after the wall+camera (§24) and case-collision (§23) fixes, curated
   into `data/dataset/wide8km/`. NOTE: this validates through **stage 03 (rectify)**;
   stages 04–08 (SAM3 isolation → texture → openings → export) still need the GPU
   (item 7) to run on these 41. The `--fit vspan` occluder question is untested at
   scale because it lives in stage 04.
   **UPDATE (§27–§29):** the sweep surfaced a **thin-crop wall-pick bug** (LoD2
   slab/parapet bands out-scoring the real facade → ~14 px slivers) — diagnosed and
   fixed with an area-based score + `min_height` gate (§28). A second **43-building
   handpicked run (§29)** then rectified 43/43 at 100 % with no slivers, exposing two
   sweep params that still need auto-adaptation (geofov `buffer_dist` for set-back,
   `px_per_m` for tall high-rises). Stage-03 pano diagnostics were also backfilled and
   the calibrate iterrows bug fixed (§27). Stages 04–08 at scale remain GPU-blocked.
7. **Doors/windows (LoD3 openings).** Separate track (see `D:\sam3\sam3\claude_main.md`):
   windows via a locally-trained **RF-DETR-Seg-Nano**, doors via **SAM3** tiled +
   multi-prompt (`door`/`entrance`/`glass door`). ~~Not yet integrated…~~
   **WINDOWS INTEGRATED — see §18.** RF-DETR windows on the isolated crop →
   projected onto the LoD2 wall → `bldg:Window` LoD3 openings in the GML (21 on
   4959322, 77 on MSH). **Doors DEFERRED**: the SAM3 door path needs ~4.56 GB and
   OOMs on this 4 GB GPU right now (§18); RF-DETR's own `door` class finds 0 on
   both. Revisit doors via CPU-SAM3 or after freeing GPU memory.
8. **Cleanup.** `mosaic_fuse` and the SemanticSAM `extract_target_building.py` are
   kept but not on the chosen path — decide whether to archive.

---

## 13. Outline registration — the ~6 m offset fix (KEPT: `--register`, GATED)

**Problem re-diagnosed.** The retrospective claimed 4959322 was "clean", but the
raw output was actually contaminated: SAM3 does **NOT** separate the yellow
neighbour from the target — it grounds `facade`/`building`/`house` to the whole
continuous classical block as **one** instance (confirmed empirically: all three
prompts return the same 17.3 % merged mask; only the modern building splits off).
So for attached same-style parcels **all** left/right separation falls on the
LoD2 outline — and that outline has the ~6 m horizontal offset, so the raw cut
included a strip of yellow neighbour on the left and clipped the target on the
right. (Diagnostic: `debug_facade_instances.py` — paints every SAM3 instance a
distinct colour + overlays the calibration dots + prints per-instance
`inside`/`covers`.)

**SAM3 cannot be coaxed into the split generically.** API has no NMS / granularity
knob (instance count = DETR query decoder filtered by confidence only); lowering
confidence yields duplicate/noisier boxes of the same objects, never a semantic
sub-split. Only appearance prompts (`"yellow facade"`) would split them = per-
building tuning = rejected. So the outline **must** be made pixel-accurate.

**Fix (1 DOF, generic, no per-building constants).** LoD2 gives a RELIABLE
width/height but UNRELIABLE horizontal position. Keep the width fixed and estimate
one horizontal shift `dx` that lands both outline edges on real image boundaries:

    E(x) = norm(Σ_inst |d/dx SAM3_mask| over the facade z-band) + 0.3·norm(vgrad)
    dx*  = argmax over VALID dx of [ Emax(lx+dx)+Emax(rx+dx) − λ·dx_m² ]

- SAM3 per-instance silhouette edges mark true building boundaries (e.g. the
  target↔modern-building seam) and are ~zero inside a continuous facade, so a
  cue-less edge (an invisible same-style seam) contributes flat energy and cannot
  mislead; a mild quadratic prior toward the LoD2 position picks the NEAREST
  boundary, not the whole-terrace end.

**The GATE (critical — MSH regression).** A fixed-width box is correctly placed
only if **both** edges hit boundaries. Apply `dx` only if both corrected edges lie
within `--reg-max-res-m` (default 2.5 m) of a boundary peak; otherwise keep the
raw outline (dx=0, low confidence). This distinguishes the two regimes:
- **4959322** (attached, width correct): both edges anchor (right −0.05 m, left
  1.4 m) → **apply +4.97 m**. Yellow contamination gone, full target captured.
- **MSH** (standalone; LoD2 width ~9 m too wide because the base polyline wraps
  the building's depth): best ungated shift −7.1 m throws the right edge into a
  −7.2 m sky void → **reject, keep raw** (the already-validated result; sky inside
  a standalone box is harmless anyway).
- Fully-embedded uniform terrace (no seam either side): also rejects → keeps raw,
  the correct fallback for the genuinely unsolvable case.

**Accuracy achieved.** ~sub-metre where an appearance boundary exists (the common
corner/end/mixed-neighbour case); the ~1 m left residual on 4959322 is a LoD2
width-vs-image mismatch, not a registration error (the right edge is anchored to
0 m). No appearance method beats this on a truly cue-less terrace.

New/updated files:
- `D:\sam3\sam3\facade_register.py` — new: shared `boundary_energy` +
  gated `estimate_shift`.
- `D:\sam3\sam3\register_outline.py` — new: standalone registration diagnostic
  (draws raw-vs-registered box + the E(x) curve; reports residuals & confidence).
- `D:\sam3\sam3\debug_facade_instances.py` — new: SAM3 all-instance colour map +
  calibration dots + selection metrics.
- `D:\sam3\sam3\extract_target_facade_sam3.py` — modified: `--register`
  (reuses the SAM3 instances it already computes; gated; writes
  `register_overlay.jpg`).

---

## 14. Stage C (flat) — texture the extracted facade onto flattened LoD2 (KEPT)

`03_gen_rectified_tile/run_3D_texturing_flat.py` already flattens each visible
wall to its dominant plane and emits one flat quad per wall + an OBJ/MTL. We added
`--wall_tex name=path` to drop the SAM3-extracted facade onto a wall instead of
re-rectifying from panos.

- **Bug fixed:** `build_facade_grid` now returns 3 values (`grid,(W,H),eff`); the
  old unpack crashed. Also switched the wall grid to `margin_frac=0.0` so the tile
  spans exactly the wall (full-quad UV maps 1:1).
- **Metric resample (not resize):** in general the extracted WIDE tile and the flat
  quad can have DIFFERENT z-ranges. A plain resize would stretch the building
  vertically. Instead `--wall_tex` + `--wall_frame` + `--wall_dx` **resample by
  absolute (u,z)**: map the quad's (u∈[0,width], absolute z) to the wide tile via
  its `frame.json` (+ registration dx). Where the quad's z exceeds the facade's
  zmax it samples the black roof band -> stays black (no stretch). NOTE: once you
  run on `-WallSurface.obj` (below) the front-wall z-range **equals** the facade's,
  so there is no band and no stretch — the resample just becomes an exact map.

**CRITICAL: run on the `-WallSurface.obj`, NOT the full building OBJ.** First runs
used the full OBJ (`flat_*_ext/`) and hit two bugs the user caught in FZKViewer —
the front wall floated ~240 m away and was too tall. Root cause: ROOF faces
(sloped, horizontal-normal component >0.3) fell into the wall bearing-groups, so
`dominant_plane_base` (a) fabricated a `base_poly` outside the building (~240 m
off) and (b) inflated the wall height (zmax 536.1 vs the true 531.9). On
`-WallSurface.obj` the front wall is a clean vertical group whose `base_poly`/
z-range equal the extraction `frame.json` exactly -> quad co-located, original
height preserved, and wall-z == facade-z so the top black band disappears too.
- **Final (WallSurface) verified:** MSH front=`east` (50.9 m, z[4.9,37.8] both),
  4959322 front=`north` (27.2 m, z[514.6,531.9] both, dx=199). Outputs
  `flat_MSH_wall/`, `flat_4959322_wall/`. Front wall co-located with side walls +
  roof + ground (software renderer `scratchpad/render_flat.py`, no GPU — headless
  open3d/EGL is unavailable on this Windows box).

**`--only_provided`**: texture ONLY the `--wall_tex` wall(s); leave all other walls
as untextured geometry. Gives a clean `wall_obj` (one textured front wall + plain
side/back walls) for the CityGML export.

Command (front wall name from the script's width print — MSH front=`east`,
4959322 front=`north`, both on `-WallSurface.obj`). **NOTE: superseded by §15** —
the current recipe uses the tight crop + plain resize (no `--wall_frame`/
`--wall_dx`); the metric-resample form below is kept for reference only:
```bash
# LEGACY metric-resample (leaves a black band when LoD2 wall > building, e.g. MSH):
python 03_gen_rectified_tile/run_3D_texturing_flat.py \
  --obj <ID>-WallSurface.obj --meta <geofov.csv> --pano_dir <panos> \
  --building_id <ID> --out <dir> --only_provided \
  --wall_tex   <front>=<...>/target_facade_quad.jpg \
  --wall_frame <front>=<...>/<ID>_frame.json \
  --wall_dx    <front>=<registration dx px, 0 if rejected>
```
Outputs: `06_run_3Dtexturing/flat_4959322_wall/`, `flat_MSH_wall/`.

### Export (§11 item 2 — DONE)
`07_final_export_citygml/final_export_citygml.py` already combines a textured
`wall_obj` + `roof_obj` + `ground_obj` into CityGML 1.0 LoD3. Rewired:
- now argparse (`--wall_obj --wall_tex --roof_obj --ground_obj --out`), was
  hard-coded to a stale stage-06 path;
- `mimeType` derived from the texture extension (was hard-coded PNG);
- **`clean_uv_bleed` default OFF** — the old filter's sign convention
  (`dominant_sign=-1`) stripped the flat quad's positive-area UVs (0 textured
  polys!). With `--only_provided` the wall_obj is already clean, so no filter is
  needed. (`--clean_uv_bleed` kept as an opt-in for legacy stage-06 meshes.)

Exports (2 textured front polys + roof + ground each):
`07_final_export/4959322_building_lod3.gml`, `DEHHALKAJ0000pOA_building_lod3.gml`.

New/updated files:
- `03_gen_rectified_tile/run_3D_texturing_flat.py` — `--wall_tex/--wall_frame/`
  `--wall_dx/--only_provided`, `build_facade_grid` unpack fix, margin_frac=0.
- `07_final_export_citygml/final_export_citygml.py` — argparse, jpeg mime,
  clean_uv_bleed default off.
- `03_gen_rectified_tile/crop_facade_to_wall.py` — new (optional; not needed,
  `--wall_frame` resamples directly).

Remaining for Stage C: **none for the black-band issue — superseded by §15.**

---

## 15. Stage C black-band fix — tight-crop → resize-to-wall (KEPT — THE GENERIC PATH)

**Re-diagnosis (empirical).** The §14 "MSH keeps thin black at its stepped
roofline" note was wrong. Measured per building (SAM3 facade top-z from the mask
vs LoD2 wall `zmax`):
- **4959322**: SAM3 top 531.91 m ≈ LoD2 zmax 531.89 m → **already perfect**, no
  black band, needs nothing.
- **MSH**: SAM3 top **31.40 m** vs LoD2 zmax **37.81 m** → the LoD2 wall is
  ~6.4 m **taller than the real building** (another symptom of MSH's bad LoD2,
  §13). The overlay confirms SAM3's mask covers the whole real building with sky
  above; the LoD2 wall simply overshoots. The old **metric (u,z) resample**
  (§14) therefore mapped the top 6.4 m of the quad to sky → a solid **black band**.
  Trimming the wall geometry is NOT safe: the MSH export includes a RoofSurface at
  z≈37.8–40.6 m, so a shorter wall would leave the roof floating over a 6.4 m gap.

**The fix (user's design — generic for any building).** The extracted facade
texture must be **black-bar-free**, then **resized** to fill the wall quad. No
metric frame, no `dx`, no fill heuristics:
- **Extractor** (`extract_target_facade_sam3.py`): now also writes
  **`target_facade_crop.jpg`** = the `--fit vspan` facade cropped to the mask
  bounding box (outer black margin/band stripped; interior atrium void kept).
- **Texturer** (`run_3D_texturing_flat.py`): the `--wall_tex` **plain-resize**
  path (no `--wall_frame`) now `crop_to_content()`s the image (safety strip of any
  residual black) then `cv2.resize` to the wall quad `(W,H)`. `--no_crop_content`
  opts out. The legacy `--wall_frame` metric-resample path is kept but no longer
  the recommended default.

**Why generic.** Where LoD2 height matches the facade (4959322) resize == the
metric map (crop 1079×681 → wall 1078×690, ~1:1, no visible change). Where LoD2
disagrees (MSH) the facade simply **fills** the wall — a mild vertical aspect
stretch (31.4 m facade → 37.8 m wall, ≈1.2×) instead of a black band — and the
wall geometry (hence roof/ground alignment) is untouched. Trade-off accepted: the
texture is scaled to the LoD2 wall rather than held at true metric scale; the wall
geometry is the authority for the final model shape.

**Validated (re-exported both).** MSH front wall now edge-to-edge facade, no black
bars; 4959322 unchanged. New GML + textures in `07_final_export/`.

Commands (note: **drop `--wall_frame`/`--wall_dx`**, point `--wall_tex` at the
crop):
```bash
python 03_gen_rectified_tile/run_3D_texturing_flat.py \
  --obj <ID>-WallSurface.obj --meta <geofov.csv> --pano_dir <panos> \
  --building_id <ID> --out <dir> --only_provided \
  --wall_tex <front>=<...>/target_facade_crop.jpg
```

New/updated files:
- `D:\sam3\sam3\extract_target_facade_sam3.py` — emits `target_facade_crop.jpg`.
- `03_gen_rectified_tile/run_3D_texturing_flat.py` — `crop_to_content()`, default
  crop-to-content on the resize path, `--no_crop_content`; removed the interim
  `fill_top` band-fill (superseded by crop→resize).

---

## 16. Silhouette-polygon wall — true corners, no black wedges (KEPT — now `--wall_shape texture`, superseded as default by §17)

**Problem (user, in FZKViewer).** Even after §15, MSH kept thin **black wedges** at
the top/bottom edges. Cause: a rectified facade is a slightly **tilted / stepped
quadrilateral** (its top edge is ~0.9° off horizontal; height varies across the
width), but the wall was built as an **axis-aligned rectangle** (2 base points ×
`zmin/zmax`). The rectangle's corners land in the black sky *outside* the facade →
black wedges (measured 3.4 % of the MSH wall face).

**Fix (user's design).** Fit the wall to the facade's **simplified silhouette
polygon** — its true corners — instead of a bounding rectangle:
- `build_silhouette_mesh()` in `run_3D_texturing_flat.py`: threshold the facade
  texture → largest external contour → `cv2.approxPolyDP(eps=--wall_simplify·peri)`
  (default 0.01). This **preserves the polygon shape** (keeps real corners/steps,
  drops only collinear points): a plain facade stays a **tilted 4-corner quad**;
  a genuinely stepped roofline keeps its steps.
- The outline's bbox maps to the wall (`u∈[0,width]`, `z∈[zmin,zmax]`) and each
  vertex UV-maps to the same texture pixel → mesh follows the content, texture
  aligns 1:1, corners are the true corners. **No stretch of the mapping** beyond
  the §15 fill-the-wall scaling.
- `earclip()` triangulates the (possibly non-convex) polygon; `write_output` now
  emits a **polygon mesh** (K verts + K per-vertex `vt` UVs + its triangles) per
  wall instead of a fixed quad. The export already reads per-vertex `vt` UVs from
  the OBJ and passes them straight to CityGML `textureCoordinates`, so no export
  change was needed.
- Toggles: `--wall_simplify` (approxPolyDP epsilon), `--no_silhouette` (fall back
  to the axis-aligned rectangle). Non-`--wall_tex` (pano-rectify) walls keep the
  rectangle via `build_rect_mesh`.

**Result.** MSH wall-face black **3.4 % → 0.2 %** (residual = a few edge px). The
GML wall is now 2 triangles of the tilted quad (z corners 37.81↔37.01 top,
5.75↔4.92 bottom) with per-vertex UVs at the true corners (not a 0/1 rectangle).
4959322 unchanged (4-vert quad, already clean). Both re-exported.

New/updated files:
- `03_gen_rectified_tile/run_3D_texturing_flat.py` — `build_silhouette_mesh()`,
  `build_rect_mesh()`, `earclip()`/`_point_in_tri()`, polygon-mesh `write_output`,
  `--wall_simplify`/`--no_silhouette`. (Removed `make_quad_verts`.)

Current recipe (unchanged command from §15):
```bash
python 03_gen_rectified_tile/run_3D_texturing_flat.py \
  --obj <ID>-WallSurface.obj --meta <geofov.csv> --pano_dir <panos> \
  --building_id <ID> --out <dir> --only_provided \
  --wall_tex <front>=<...>/target_facade_crop.jpg
```

---

## 17. Wall from the LoD2 outline (not the texture) — coincides with roof (KEPT)

**Problem (user, FZKViewer).** After §16 the black band/wedges were gone, but the
textured front and the real LoD2 geometry read as **two separate surfaces**. Cause:
§16 built the wall from the **texture's** silhouette, whose top edge tilts one way
(37.81→37.01 across the width) while the **LoD2** front/roof edge tilts the *other*
way (37.2→37.8). So the flat quad's top and the LoD2 roof's bottom crossed instead
of meeting. (MSH is a U-shaped/atrium block — its east "wall" group spans 16.5 m in
depth; flattening the front to a quad while keeping the real roof/side walls exposes
any top-edge mismatch.)

**Fix (user's choice: LoD2 outline, simplified).** Build the wall from the REAL
LoD2 front-wall geometry instead of the photo, so it shares the roof/ground's
source and coincides with it:
- `build_lod2_outline_mesh()` — rasterise the dominant-plane faces in `(u,z)`, take
  the outer contour, `approxPolyDP` → a clean polygon that **preserves the wall's
  original shape** (its true tilt / stepped top / **roofline notches**) while
  collapsing the triangle soup. Placed on the dominant plane via `base_poly`, so it
  is coplanar with the LoD2 front and its top meets the roof.
- **`--wall_simplify` is an ABSOLUTE tolerance in METRES (default 0.5), not a
  fraction of perimeter.** The first cut used `0.01·perimeter` (~1.7 m on MSH's
  50 m front), which **erased the upper notch** and flattened the outline back to a
  rectangle (user caught this in FZKViewer). A metric tolerance preserves any
  notch/step deeper than 0.5 m and drops only sub-0.5 m jaggedness, independent of
  building size. `earclip` triangulates the resulting non-convex (U-shaped) polygon
  exactly (verified polygon-area == triangle-area).
- The facade texture is UV-projected onto it (outline bbox → full texture). Because
  the wall now maps to the FULL frame, the texture's own tilt-wedge black would
  reappear, so `deskew_to_content()` first **perspective-warps the facade content
  quad to fill the frame** (verticals straight, no black). Wall-face black 2.7 % →
  **0.19 %**; MSH front now coincident with roof (verified in a CPU wireframe).
- `--wall_shape {lod2(default),texture,rect}` selects the geometry source;
  `texture` = §16 behaviour (mesh follows the photo, no deskew); `--no_deskew`,
  `--wall_simplify` tunables. Non-`--wall_tex` walls stay rectangles.

**Result.** Re-exported. MSH front = **6-vertex notched polygon → 4 textured
triangles**, coincident with the roof (GML textured-wall z = {4.9, 36.3, 37.2,
37.8} — 36.3 is the preserved notch bottom); ~0.2 % black. 4959322 = plain 4-vertex
quad (no false notch). **Notch preservation validated on the back (west) wall too**
— its bigger top-centre notch → 8-vertex U-polygon, 6 triangles, exact coverage
(the user asked to confirm on the deeper back notch).

New/updated files:
- `03_gen_rectified_tile/run_3D_texturing_flat.py` — `build_lod2_outline_mesh()`
  (metric `--wall_simplify`), `deskew_to_content()`, `--wall_shape`/`--no_deskew`;
  `--wall_shape lod2` default.
- `03_gen_rectified_tile/debug_wall_mesh.py` — **new diagnostic** (no GPU needed):
  `--mode wire` CPU matplotlib wireframe of the textured wall + roof/ground (the
  "separate surfaces" coincidence check); `--mode black` samples each textured wall
  face through its per-vertex UVs and reports the black fraction actually visible on
  the wall (the 3.4 %→0.2 % metric used throughout §16–17). `--mode both` for both.

Open follow-up (deferred by user): interior rings to cut the atrium/passage void as
an actual hole — will be revisited with **window/door extraction** (the openings
step), where those regions are excluded anyway.

---

## 18. LoD3 window openings — extract → project → GML (KEPT — windows only)

Integrated the openings track (`D:\sam3\sam3\claude_main.md`) with the isolated
facade. **Windows done end-to-end; doors deferred (VRAM).**

**Input = the isolated `target_facade_crop.jpg`** (the SAME image the wall is
textured from), so detections map 1:1 onto the wall.

1. **Extract windows** — `D:\sam3\sam3\extract_windows_rfdetr.py` (new, promoted
   from the throwaway probe). Our fine-tuned **RF-DETR-Seg-Nano** checkpoint
   (`rfdetr_local_train_with_doors/checkpoint_best_total.pth`), `window` class only.
   Emits `windows_mask.png`, `windows_overlay.png`, `windows_polys.json`
   (per-instance simplified contours in crop pixels). **21 windows on 4959322
   (clean), 77 on MSH (high recall, rough/overlapping on the glass, a few
   ground-floor false positives).** Peak VRAM **0.53 / 1.08 GB** — fits easily.
2. **Project onto the wall** — `03_gen_rectified_tile/project_openings_to_wall.py`
   (new). REPLAYS the texturer's exact deterministic chain
   (`crop_to_content → resize(W,H) → deskew_to_content`), reading the wall's
   `frame.json` (base_poly/zmin/zmax/W/H), then the same linear UV→3D map as
   `build_lod2_outline_mesh` (`uf=px/W, zf=1−py/H` → point on the wall plane). The
   `content_bbox`/`deskew_matrix` here MUST stay identical to
   `run_3D_texturing_flat.py`. Writes `<id>_<wall>_openings.json` (3D rings + UVs)
   + `openings_check.png` (polys drawn on the deskewed wall texture). **Alignment
   verified**: on 4959322 all 21 land exactly on the windows; on MSH they track the
   bays through the deskew (projection sound; roughness is a detection issue).
3. **Regularise to PERFECT rectangles** (`project_openings_to_wall.py --regularize
   --grid_snap`, added after the user asked for "perfect shape … like the reference
   GML"). Each rough contour → its axis-aligned `(u,z)` bounding **rectangle**;
   `--grid_snap` clusters left/right/top/bottom edges to shared facade lines
   (`_snap1d`, tol `--snap_m` 0.5 m) so aligned windows line up into a clean grid
   (the paper's "re-projection result"); `_merge_overlaps` unions any overlapping
   rectangles so the set is **disjoint** (required for valid interior-ring holes) —
   4959322 stays 21, MSH 77→64.
4. **Export with HOLES** — `final_export_citygml.py --openings <json> --cut_holes`.
   `append_wall_with_holes()` reconstructs the front wall's outer boundary from its
   triangles and emits it as **ONE `gml:Polygon` with the windows as interior-ring
   holes** (winding forced opposite the exterior via `_signed_area_uz`), plus a
   `bldg:opening/bldg:Window` surface per hole — **exactly the reference
   `DEBY_LOD3_4959322.gml` structure** (WallSurface polygon-with-holes + Window
   openings). Textured: one `app:target` per polygon, one `textureCoordinates` per
   ring (exterior + each hole). Falls back to coplanar if the boundary isn't a clean
   loop.

**Validated (`scratchpad/render_holes.py` — CPU, parses the GML back):**
| Building | Holes | Inside exterior | Overlaps | Exterior |
|---|---|---|---|---|
| 4959322 | 21 | 21/21 | 0 | 4-vert quad, clean 7×3 grid |
| MSH | 64 | 64/64 | 0 | 6-vert (roofline notch kept), atrium void left solid |
Both GMLs parse; 4959322's **21 Windows == the reference's 21**. The reference has
147 interior rings only because it models each window as a recessed multi-face box;
ours are flat rectangular openings (same semantic structure, simpler fidelity).

**Representation: interior-ring HOLES (like the reference), not coplanar.** The
earlier coplanar fallback is kept (`--openings` without `--cut_holes`) for when
detections overlap; regularisation makes them disjoint so real holes are valid.
Remaining quality gap is detection, not geometry: MSH glass bays merge into larger
rectangles; masonry (4959322) is crisp.

**Doors deferred — hard 4 GB VRAM ceiling.** SAM3 image inference needs **~4.56 GB**
(fp32 weights ~3.3 GB + CUDA context + 1008² activations) — *more than the 4 GB
card*, so it OOMs regardless of other apps (the retrospective's SAM3 runs only
survived via Windows CUDA sysmem-fallback, which isn't kicking in now). Confirmed:
single-prompt probe OOMs; `expandable_segments` is a no-op on Windows; bf16 weights
break SAM3's autocast (fp32 activation × bf16 weight in the decoder FFN). Image size
doesn't matter (SAM3 always resizes to 1008²), so tiling won't save it. RF-DETR's
`door` class finds 0 on both (domain shift, per claude_main.md). Options to revisit:
run SAM3 doors on **CPU** (16 GB RAM, slow), or free GPU memory.

New/updated files:
- `D:\sam3\sam3\extract_windows_rfdetr.py` — new (window extractor, offline).
- `03_gen_rectified_tile/project_openings_to_wall.py` — new (crop→wall 3D projection;
  `--regularize`/`--grid_snap`/`--snap_m`/`--merge_iou`/`--no_merge`: perfect
  rectangles + grid snap + disjoint merge).
- `07_final_export_citygml/final_export_citygml.py` — `--openings`, `--cut_holes`,
  `_add_openings()` (coplanar), `append_wall_with_holes()` (interior-ring holes);
  texture data unified to `(poly_id, [(ring_id, uv), …])` so one polygon can carry
  exterior + hole texcoords.

Command (perfect-rectangle holes, current recipe):
```bash
# regularise + grid-snap the detected windows onto the wall
python 03_gen_rectified_tile/project_openings_to_wall.py \
  --crop <crop> --polys <windows_polys.json> --frame <id>_<wall>_frame.json \
  --regularize --grid_snap --out <dir>
# export CityGML LoD3 with the openings CUT AS HOLES
python 07_final_export_citygml/final_export_citygml.py \
  --wall_obj <textured_mesh.obj> --wall_tex <..._rectified.jpg> \
  --roof_obj <roof> --ground_obj <ground> \
  --openings <id>_<wall>_openings.json --cut_holes --out <out.gml>
```

Outputs: `04_run_tex_extraction/target_{4959322,MSH}_sam3_wide_reg_quad/`
(`windows_*`, `*_openings.json`, `openings_check.png`);
`07_final_export/{4959322,DEHHALKAJ0000pOA}_building_lod3_openings.gml` (holes).

---

## 19. Reorganization into `T2LOD3/` + full end-to-end re-run (KEPT — CURRENT LAYOUT)

The final-path scripts were scattered across two repos (`D:\Texture2LoD3\03_..07_`
and `D:\sam3\sam3`). Consolidated into **`D:\Texture2LoD3\T2LOD3\`** — a clean,
**renumbered-to-real-pipeline**, final-path-only tree. Everything is a **copy**; the
original numbered folders and `D:\sam3\sam3` are untouched.

**New numbering (data flow, not the legacy 7-stage layout):**
`01_download_metadata` → `02_run_geofov_cal` → `03_rectify` → `04_isolate_facade`
→ `05_extract_obj` → `06_extract_openings` → `07_texture_wall` → `08_export_citygml`.
- 01/02 unchanged (copied as-is). 03 = `model_guided_rectifier.py`. 04 = the SAM3
  extractor + `facade_register.py` + `project_building_outline.py` (+ `diagnostics/`:
  `register_outline.py`, `debug_facade_instances.py`, `test_facade.py`). 05 =
  CityGML2OBJs. 06 = `extract_windows_rfdetr.py`. 07 = `run_3D_texturing_flat.py` +
  `project_openings_to_wall.py` (+ `diagnostics/debug_wall_mesh.py`). 08 =
  `final_export_citygml.py`. `03_rectify/diagnostics/` also holds
  `calibrate_projection.py`.
- **Two import fixes for the split** (edited in the copies only): the texturer's
  `import model_guided_rectifier` now `sys.path`-inserts `../03_rectify`;
  `register_outline.py`'s `from facade_register import …` inserts its parent.
- **Left out** (superseded, still in the old tree): SemanticSAM extractor, raycast
  texturing, `mosaic_fuse`, legacy calibration/GT helpers.
- **Two venvs unchanged**: 01/02/03/05/07/08 use `D:\Texture2LoD3\test`; 04/06 use
  `D:\sam3\test`. Full recipe + gotchas documented in `T2LOD3/README.md`.

**Data lives under `T2LOD3\data\`** (user-created): `input/` (the two LoD2 GMLs);
`output/<NN_stage>/<action>_<ID>/` following the 01/02 convention
(`metadata_<ID>`/`geofov_<ID>` → `rectify_<ID>`, `isolate_<ID>`, `extract_obj_<ID>`,
`openings_<ID>`, `texture_<ID>`, `export_<ID>`). Building IDs: **4959322** and
**DEHHALKAJ0000pOA**.

**Full 03–08 re-run on this layout (both buildings) — validated:**
| Stage | 4959322 | DEHHALKAJ0000pOA (MSH) |
|---|---|---|
| 03 rectify | dfw7, 100 % cov, 40 px/m | pgoD0, 100 % cov, **30 px/m** |
| 05 extract_obj | Wall/Roof/Ground OBJs | Wall/Roof/Ground OBJs |
| 04 isolate | outline + reused crop | outline + reused crop |
| 06 windows | 21 | 77 |
| 07 texture+openings | north, 4-vert quad, 21 openings | east, 6-vert notch, 64 (77→64) |
| 08 export | GML OK, 21 Windows + 21 holes | GML OK, 64 Windows + 64 holes |

Counts match §18 exactly; both GMLs parse (1 Wall/Roof/Ground each, interior-ring
holes == Window count).

**Two run-time gotchas discovered/fixed:**
1. **MSH rectification OOMs at 40 px/m** (CPU RAM): its 6106×3946 grid × single-mode's
   6+ candidate float64 layers peak ~7.5 GB and numpy fails to alloc against ~9 GB
   free. Ran MSH at `--px_per_m 30` (0.56× arrays) → fits, full wide context kept.
   Harmless downstream (frame.json records px_per_m; SAM3/RF-DETR resize anyway).
   4959322 stays at 40.
2. **The `D:\sam3\test` venv's `sam3` is a COPY install missing its `assets/` dir**,
   so `build_sam3_image_model()` can't find `bpe_simple_vocab_16e6.txt.gz`. Fixed by
   copying `D:\sam3\sam3\sam3\assets\` → `D:\sam3\test\Lib\site-packages\assets\`.

**Stage 04 (SAM3) was NOT re-run — reused the validated prior crops.** SAM3 image
inference **hard-segfaults** (exit 139) on the 4 GB GPU (~4.56 GB needed; the §11-item-7
/§18 ceiling — `expandable_segments` is a no-op on Windows, no sysmem-fallback this
time). `build_sam3_image_model(device=…)` exists but ~15 hardcoded `.cuda()` calls in
the installed package (`io_utils.py`, `position_encoding.py`, `decoder.py`) force CUDA,
so CPU needs package patching (deferred). Instead copied the validated
`target_facade_crop.jpg` (+ masks/overlays) from
`data/pipeline_output/04_run_tex_extraction/target_{4959322,MSH}_sam3_wide_reg_quad/`
into `output/04_isolate_facade/isolate_<ID>/` (with `_PROVENANCE.txt`). This is
**consistent** because 06/07/08 are resolution-independent — windows detect on the
crop, the wall textures by crop→resize→deskew onto the LoD2 geometry, and openings
replay that same chain, so one crop per building carries through regardless of the
tile's px/m.

Open follow-up: to make stage 04 truly fresh, either patch the `sam3` package for CPU
(slow) or run on a >4 GB GPU, then regenerate crops from the new rectified tiles and
re-run 06–08.

New/updated files:
- `T2LOD3/` — new consolidated tree (26 scripts + `README.md`); `03_rectify/diagnostics/
  calibrate_projection.py` added; texturer + `register_outline.py` path-bootstrap edits.

---

## 20. Mapillary as the panorama source (GSV/streetlevel dead) — KEPT

The `streetlevel` GSV path (stage-01 `download_metadata.py`) broke, so panoramas now
come from **Mapillary**. New `T2LOD3/01_download_metadata/download_metadata_mapillary.py`
(+ `README_mapillary.md`), a drop-in stage-01 alternative producing the SAME contract:
`<pid>.jpg` equirectangular panos + a metadata CSV with `pid,lat,lng,heading,degree`.

- Mapillary Graph API v4 (`graph.mapillary.com`), needs a FREE access token (`MLY|...`)
  via `--token`/`MAPILLARY_TOKEN`. Claude can't create the account; user supplies it.
- **Equirectangular only.** Mapillary mixes flat + spherical; the rectifier needs 360
  equirect, so filter `camera_type in {spherical, equirectangular}` (Hamburg test
  street: 28 spherical of 1563 images).
- Heading: pano centre column = `compass_angle` (CW from North). Verified on the first
  Hamburg building via the calibrate overlay (dots land on the facade) → NO
  `--heading_offset` needed for Hamburg.
- Modes: `--bbox` / `--center+--radius` (Graph search), `--pids` (Entity API by exact
  id, from discovery — precise, dedups), `--metadata_only` (scout coverage, no download),
  `--cache_dir` (shared dedup cache, §25).

## 21. Ban-safe pano-first discovery — vector tiles + local join — KEPT

Goal: find LoD2 buildings with Mapillary 360 coverage without tripping rate limits.

**API limits (Mapillary docs, per app):** Entity `graph.mapillary.com/:id` 60,000/min;
Search `/images?bbox` 10,000/min; tiles `tiles.mapillary.com` 50,000/day. Image JPGs
come from the scontent CDN (not rate-limited). Whole-session usage was ~a few hundred
requests — trivially under budget.

**Why not the image API for discovery:** `/images` has NO camera_type filter, so a 1 km²
urban bbox returns ~50k mostly-flat images across ~30 paginated pages = ban risk.

**Discovery (`discover_panos_mvt.py`, new):** reads the `mly1_public` **vector tiles** —
the same tiles that draw Mapillary's green coverage lines. ONE compact request per
~1.5 km z14 tile (measured ~2.9 s = 2.0 fetch + 0.4 decode + 0.5 sleep), each
`image`-layer point already tagged `is_pano`. Disk-cached (`mvt_cache/`, re-runs = 0
API), `--sleep` throttle, `--max_tiles` guard. Output `panos.csv`. Needs
`mapbox_vector_tile` + `mercantile` (pip, into `D:\Texture2LoD3\test`).
- **MVT y-flip bug (FIXED).** `mapbox_vector_tile.decode()` returns geometry Y-UP
  (origin bottom-left), so latitude is `south + (py/extent)*(north-south)`, NOT
  `north - …`. The y-down version was off by ~a full z14 tile height (~790 m) and
  silently mis-matched panos to buildings (nearest_m=0 everywhere; downloaded panos
  ~790 m away → geofov empty → rectify aborted). Longitude is linear west→east
  (correct as-is). Verified against a known image id (recovers true lat to 6 decimals).

**Match (`match_panos_to_buildings.py`, new):** ZERO API. Joins `panos.csv` to LoD2
GroundSurface footprints (only tiles overlapping the pano extent, selected by filename
E/N km), shapely-2 STRtree. Output `candidates.csv` (building_id, tile_file, centroid,
n_panos, nearest_m, pano_pids) sorted by coverage.

**Validated:** 8×8 km district = 56 vector-tile requests → 9,112 panos → **631 candidate
buildings** across 33 tiles (6 with 50+ panos, 35 with 30-49, 54 with 20-29). See
`README_discovery.md`.

## 22. Target building from whole-Hamburg LoD2 + stage-02/diagnostic generalization fixes — KEPT

LoD2 for all of Hamburg lives in `D:\Texture2LoD3-main\data\HAMBURG_LOD2\` (783 one-km
tiles `LoD2_32_<E_km>_<N_km>_1_HH.gml`, CityGML **1.0**). `D:\Texture2LoD3-main\
split_citygml.py` splits a tile into per-building GMLs. Locate a building's tile by
converting its lat/lon to UTM 25832 (pyproj) → `E//1000,N//1000`.

Three generalization fixes (all backward-compatible):
- **stage-02 `geofov_utils.parse_ground_surface`** hardcoded the CityGML **2.0**
  namespace → found no GroundSurface in Hamburg's 1.0 files → made namespace-agnostic
  (`.//{*}GroundSurface`). Verified on 1.0 (Hamburg) + 2.0 (Bavaria).
- **stage-02 `run_geofov.py`** → argparse (`--meta/--buildings_dir/--out/--building_id`),
  was hardcoded paths.
- **`calibrate_projection.py`** matched `df['pid']==pid` as strings, but Mapillary pids
  are pure integers (pandas int64) → no match → all overlays ERROR. Compare stringified
  both sides.

## 23. Batch sweep driver + the CASE-COLLISION extraction fix — KEPT

`run_sweep_02_03.py` (new): candidates.csv → per-building download → geofov → rectify →
calibrate, for every building >= `--min_panos`. Resumable, `--max_buildings` cap,
`--force_rectify` (re-rectify with cached download/geofov after logic changes),
`--recheck`.

**CRITICAL bug found & fixed — case-insensitive filename collision.** `split_citygml.py`
writes `building_<id>.gml`; two gml:ids differing only in CASE (e.g. `…QMV` vs `…QMv`)
collide to one filename on Windows (the second gets a `_1` suffix), so the runner's
`building_<id>.gml` lookup opened the WRONG building → geofov ran on a footprint ~1 km
from the panos → empty geofov → rectify "no usable cameras" → false failure. Fixed:
`extract_building_by_id(tile_root, bid, out)` matches the **exact gml:id attribute**
(case-sensitive), not the filename. This alone recovered ALL 5 wide8km "failures" →
41/41 buildings rectified. **Always extract by exact gml:id, never by filename on a
case-insensitive FS.**

**geofov empties handled:** geofov re-runs if its CSV is empty (`csv_has_data`); a
still-empty geofov = genuinely no camera sees the building → recorded in a persistent
`<tag>_no_coverage.csv` skip-list, the empty folder deleted, rectify skipped; future
runs skip listed ids (unless `--recheck`). Cleaned 35 stale empty geofov folders from
the flip-era first sweep.

## 24. Rectifier wall + camera selection — pick by FRONTAL COVERAGE — KEPT

The city-wide sweep exposed that the original selection produced many <50%-coverage /
failed tiles. Root causes and fixes in `model_guided_rectifier.py`:
1. **Wall selection** (`pick_facade_walls`) was WIDTH-dominant vs the camera centroid →
   picked wide courtyard/back walls the survey car never faced. Now scores each wall by
   **best single camera's coverage × width** via `coverage_mask()` (the geometric
   back-face/grazing cull from sample_camera, no pano pixels) over a coarse margined
   grid. Pass ALL camera xys, not the centroid.
2. **Single-camera pick** (the DOMINANT bug): was `argmax(sum cos_incidence/dist)` — a
   very CLOSE camera seeing a tiny sliver blew up (1/dist) and won at <10% coverage.
   Pure max-coverage instead picked a GRAZING edge-on camera → a stretched smear at
   100% "coverage". FINAL metric: **frontal coverage = `argmax(sum of cos_incidence over
   covered pixels)`** (quality is now `cos_incidence`, no /dist). A sliver has too few
   pixels; a grazing smear has tiny per-pixel cos → the most head-on, widest view wins.
   Verified visually: OAA 5.9%→grazing-smear→clean frontal; O4x, qKD likewise.

Genuinely unobservable buildings (all walls edge-on/behind the panos) correctly abort at
0% rather than emitting garbage.

## 25. Per-building pano layout + dataset curation — KEPT

- **Per-building panos:** `01_download_metadata/<tag>/<building_id>/` = that building's
  `<pid>.jpg` + `metadata.csv`, self-contained. Deduped by a shared
  `01_download_metadata/_pano_cache/` (`download_metadata_mapillary.py --cache_dir`
  copies from cache instead of re-downloading). Old shared `<tag>_panos/` migrated away.
- **Curated dataset** (`curate_dataset.py`, new → `data/dataset/<tag>/`): per building
  `facade.jpg` + `frame.json` + `calibrate.jpg`, + `manifest.csv` (id, tile, coverage,
  wall_width_m, z-range, px/m, n_panos, centroid lon/lat, best_pid). Only >= coverage_min
  (99%).

## 26. Hamburg generalization — RESULT

Cold-start city-wide run given only a street + the whole-Hamburg LoD2:
- Discover (vector tiles, cached) → match (local, 0 API) → 631 candidates in an 8×8 km
  district.
- ≥30-pano cut = 41 buildings; after the wall+camera (§24) and case-collision (§23)
  fixes: **41/41 rectified at clean 100% frontal coverage**, curated into
  `data/dataset/wide8km/` with a manifest.
- Per-unit costs measured: MVT tile ~2.9 s (cached after); pano download ~1.5 s / 1.8 MB
  (Entity + CDN, deduped); rectify ~30 s median @ 30 px/m.

Recipe: `discover_panos_mvt.py` → `match_panos_to_buildings.py` →
`run_sweep_02_03.py --min_panos N --force_rectify` → `curate_dataset.py`.

New/updated files (this generalization phase):
- `01_download_metadata/download_metadata_mapillary.py` — new (Mapillary downloader;
  `--pids`/`--cache_dir` modes); `discover_panos_mvt.py`, `match_panos_to_buildings.py`
  — new (ban-safe discovery + local join); `README_mapillary.md`, `README_discovery.md`.
- `02_run_geofov_cal/geofov_utils.py` — namespace-agnostic GroundSurface;
  `run_geofov.py` — argparse.
- `03_rectify/model_guided_rectifier.py` — `pick_facade_walls` (best-single-cam
  coverage), `coverage_mask()`, frontal-coverage single-cam pick, quality=cos_incidence.
- `03_rectify/diagnostics/calibrate_projection.py` — stringified pid match.
- `run_sweep_02_03.py` — new (batch driver; `extract_building_by_id`, no-coverage
  skip-list, per-building panos + cache, `--force_rectify`/`--recheck`).
- `curate_dataset.py` — new.

---

## 27. Full pano-diagnostic backfill + calibrate iterrows bug + empty-folder cleanup — KEPT

The `03_rectify` output had three tiers: 36 **empty** folders, 16 with only the 3
core outputs (tile+mask+frame, **no `calibrate/`**), and the rest with full
per-pano diagnostics. Goal: every one of the 41 wide8km + 2 originals (4959322,
DEHHALKAJ0000pOA) must have the `calibrate/` overlays (one `calib_<pid>.jpg` per
geofov camera). 30 of the 41 already did; **13 were missing** (11 wide8km + both
originals) — their rectified tiles existed and were validated, so only the
diagnostics needed regenerating from the existing GML + panos + geofov (no
re-rectify).

**Latent bug found (`03_rectify/diagnostics/calibrate_projection.py` batch mode).**
It read each pid via `df.iterrows()`. When **every** geofov CSV column is numeric —
which happens when `building_id` is written as an int (`4`) rather than the gml:id
string — pandas upcasts the whole row Series to float64, so `str(row['pid'])`
becomes `"…984.0"` and never matches `<pid>.jpg` → **0 overlays** ("NO PANO" for
all). The 30 already-done buildings only worked because their `building_id` was a
string (row stayed object dtype, pid kept int64). Fix: **iterate the `pid` COLUMN
directly** (`for pid_val in df['pid']`), which preserves int64 (Mapillary) / object
(GSV) dtype so `str()` is exact either way. Backfilled all 13 (MSH shows 9 overlays
for 16 panos — correct: its geofov has only the 9 cameras that see the facade).

**Cleanup:** the 36 empty `rectify_*` folders were stale leftovers from the earlier
buggy `sweep`-tag run (none among the 43 targets — verified by set-difference);
deleted.

New/updated files:
- `03_rectify/diagnostics/calibrate_projection.py` — `run_batch` iterates the pid
  column (was iterrows float-coercion bug).

---

## 28. THIN-CROP wall-pick bug — diagnosis + AREA-based fix (KEPT — `min_height` gate)

**Symptom (user):** many rectified tiles "not at all usable"; some **cropped
absurdly thin** (e.g. DEHHALKAV0000vuI **1316×14 px**, WWJ 1831×15, DEHHALKA10003qv7
5553×49). Diagnostic over all 58 tiles (picked wall height from `frame.json` vs the
tallest genuinely-vertical wall in the GML): **3 BROKEN-CAP + 5 SHORT-PICK, 49 OK.**

**Trigger (confirmed empirically).** LoD2 splits a facade into many narrow per-bay
`WallSurface` polygons **plus thin horizontal strips** (floor-slab / parapet edges,
z-span **0.17–0.6 m**) that run the **full facade width** — so a strip is WIDER than
any single tall bay. `pick_facade_walls` scored `best_cov × width` with only a
`min_width` floor and **no height requirement**, so a 14.6 m×0.17 m band (score
14.6) beat the real 14 m×19 m facade (14.0). Then `build_facade_grid`'s
`height_m = zmax − zmin ≈ 0.17 m` → `H ≈ 14 px`. **Key subtlety:** these strips are
near-VERTICAL (Newell `nz≈0`), so a normal-orientation "is it vertical" check does
**NOT** catch them — the discriminator is HEIGHT. The SAME defect corrupts the
calibrate overlay (its own `get_main_wall_points` is also height-blind), so the
overlay dots collapse into a tiny cluster on the horizon — overlay and tile fail
together from one root cause.

**Fix (KEPT).** Score by **covered AREA = best_cov × width × height** + a hard
`min_height` floor (default 2.5 m) in `pick_facade_walls`; mirror the height gate in
`calibrate_projection.py:get_main_wall_points`. Area makes a 0.2 m band negligible
and also fixes short-wide base courses / short-wall SHORT-PICKs (9jX, ol1) that
`cov×width` mis-ranked. Validated (direct picker call, then full re-rectify): vuI
0.17→**18.9 m**, WWJ 0.18→**17.1 m**, 10003qv7 0.55→**26.1 m**, ol1 7.27→**32.6 m**,
all 100 % coverage. Did **not** regress the wide8km picks (coverage-dominant; the
main facade is normally both widest and tallest).

Secondary usability modes noted but NOT the thin bug (left as-is): the wide margin
(`margin_frac=1.0` = ⅔ sky/ground by design, context for SAM3); and visibility
failures (a picked wall whose best camera is occluded/grazing → sky or a foreground
container), a separate camera/occlusion axis.

New/updated files:
- `03_rectify/model_guided_rectifier.py` — `pick_facade_walls` score = `cov*width*
  height`, new `min_height=2.5` gate.
- `03_rectify/diagnostics/calibrate_projection.py` — `get_main_wall_points` drops
  walls with z-span < 2.5 m before scoring.

---

## 29. Handpicked 43-building run (01→03) + geofov/px_per_m EDGE PARAMS — KEPT

Ran stages 01→03 (Mapillary download → geofov → rectify + calibrate) on 43
user-handpicked ids (`D:\Texture2LoD3\handpicked_buildingID.txt`) via
`run_sweep_02_03.py --tag handpicked --min_panos 1 --force_rectify`. **"360 panos"
means 360° SPHERICAL panos, not a count** — several handpicked have only 8–28, so
`--min_panos` MUST be low (the default 20 would wrongly skip them).

Coverage sourcing: 35 were already in `discover_wide8km/candidates.csv`; the other 8
were a separate SOUTHERN cluster (LoD2 tiles 563/564/565_5933) needing fresh MVT
discovery (`discover_panos_mvt.py --tiles …` → 1,502 panos). 6 street-facing matched
at 25–60 m; **2 set-back (pGs, pZx)** only matched with
`match_panos_to_buildings.py --max_dist 100`. Merged →
`data/output/01_download_metadata/discover_handpicked/candidates_handpicked.csv`.

**Result: 43/43 rectified at 100 % coverage, NO slivers** (the §28 min-height fix).
Contact-sheet check: ~40 clean facades; pZx / pRF / pTk are **data-limited, not
bugs** (single far pano / set-back / only the lower floors of a 96 m tower).

**Two edge-case params the sweep does NOT yet auto-adapt (fixed by hand):**
1. **geofov `--buffer_dist` (default 50 m)** = max camera→building distance to count
   as "sees it" (`geofov_utils.compute_point_fov` buffers the camera and requires
   footprint intersection). A SET-BACK building whose nearest pano is >50 m
   (DEHHALKAJ0000pRF: 56 m) gets an **empty geofov → recorded no-coverage**. Fix:
   `run_geofov.py … --buffer_dist 80` → pRF 0→160 cameras, then rectified 100 %.
2. **rectify `--px_per_m` (sweep default 30)** OOMs on a genuinely TALL building:
   DEHHALKAJ0000pTk is a real ~96 m high-rise (125×96 m facade) → margin-1.0 grid
   11272×8669×3 float64 = 2.18 GB/layer × single-mode candidates →
   `_ArrayMemoryError`. NOT caused by the area wall-pick (the 125 m wall is both
   widest and largest-area). Fix: re-rectify that one at `--px_per_m 15` (~27 MP).

Follow-up (deferred): make the sweep pick `px_per_m` from a target-megapixel budget
and widen `buffer_dist` for set-back candidates, so city-scale runs self-handle both.

New/updated files:
- `data/output/01_download_metadata/discover_handpicked/` — new (MVT panos.csv +
  candidates_handpicked.csv for the 43).
- `data/output/03_rectify/rectify_<43 ids>/` — tiles + `calibrate/` overlays;
  `handpicked_summary.csv` (43 ok).

---

## 30. ABSOLUTE-MARGIN rectify default + full 93-tile re-run + review — KEPT (`--margin_abs`)

**Context.** Prepping the repo for a GitHub push + a uni-PC-pool test (which HAS a
GPU, so stages 04–08/SAM3 will finally run at scale there). Before that, the user
wanted the stage-03 output audited, because "rectification accuracy is the key to
segmentation / feature extraction" and "only very few buildings are usable — many
are still cropped."

**Review method (KEPT — `scratchpad/contact_sheet.py`).** A labelled contact sheet
of all **93** `rectify_*` tiles (2 sheets, sorted by picked-wall height, colour-coded
by height band). This is the fastest way to audit a city-scale rectify run visually;
frame.json height alone under-reports (a grazing camera is 100 %-"coverage" but a
smear). First pass: **~40 usable, ~20 marginal, ~33 broken.**

**Root cause of the UN-diagnosable failures.** The tile was cropped to the picked
LoD2 wall's extent with a **proportional** margin (`margin_frac·dim`). When the wall
pick was wrong/thin OR the best camera was grazing, the vertical extent collapsed
(two folders were literally **14–15 px tall** — the pre-§28 `vuI`/`WWJ` slabs, which
had never been re-rectified since the min-height fix). A 14 px sliver hides *why* it
failed.

**Fix (KEPT — user's choice "wide ortho, absolute margins").** New
**`--margin_abs` (default 20 m)** in `model_guided_rectifier.py`: a FLOOR on the
context pad, `pad = max(margin_frac·dim, margin_abs)` on all four sides, added to
`build_facade_grid` (`margin_abs_x/z`), threaded through `run()`, recorded in
`frame.json` (`margin_abs`). Guarantees a full sky-to-ground scene ALWAYS renders on
the wall plane, so a bad pick / grazing camera / foreground occluder is at least
VISIBLE. **Tall buildings are untouched** — their proportional margin already exceeds
the floor (pOA 32.89 m → byte-identical dims; the floor only rescues sub-20 m-margin
picks). It makes failures *diagnosable*, it does NOT fix them.

**Full re-run (KEPT — `scratchpad/rerun_rectify.py`).** Re-rectified every
`rectify_<bid>` folder **in place**, reusing each building's EXISTING `px_per_m` from
its current frame.json (preserves the OOM-safe `pTk`=15 / `4959322`=40 / rest=30),
backing up old tile+frame to `scratchpad/rectify_backup/`. Inputs located by tag
(GML `data/input/<tag>/<bid>/<bid>.gml`; panos `…/01_download_metadata/<tag>/<bid>/`;
geofov `…/02_run_geofov_cal/geofov_<bid>/geofov_<bid>.csv`; tags handpicked/wide8km/
sweep; originals top-level). **Gotcha:** the old **`sweep`-tag** panos live flat in
the shared `_pano_cache/` (no per-building folder) — 10 buildings first came back
`missing-input`; fixed by falling back to `_pano_cache` as `--pano_dir` (the rectifier
reads pids from the geofov CSV, so a flat cache dir works). **Result: 93/93 re-rectified.**
Height fixes: vuI 0.17→18.9, WWJ 0.18→17.1, paZ 3.68→18.75, 4900003B 3.56→25.97,
pMZ 23.0→31.9 (several also re-picked taller under the current area/min-height logic).

**Post-fix review (KEPT — the honest state of stage 03).** No tile is a sliver now.
Buckets (~): **~50 clean frontal · ~15 oblique-recoverable · ~28 data-limited.** The
data-limited ones are now OBVIOUSLY so:
- **Grazing / edge-on smear (~14)** — vA5, G0003Q, G0003W, pGs, pc0, u0000F, 004usF,
  osI, 056zv, pZj, opH, 0011ld, g000BR, P5t. NOT occluded/far — a near-head-on camera
  often exists but the §24 frontal-coverage picker still selects a near-edge-on one.
  **This is the one remaining bucket that is fixable in CODE** (camera-selection axis).
- **Foreground occluder (~4)** — 0000fm/w04 (shipping containers), vuI (kiosk),
  pTk (camera inside the 96 m tower's arcade).
- **Set-back / too far (~4)** — pRF, pZx, zx0, X0008N.
- **Genuinely short structure (~4)** — p1z/00589M (viaduct/bridge), oqv/p8k (embankment
  retaining walls) — correctly short, full context now visible.

New/updated files:
- `T2LOD3/03_rectify/model_guided_rectifier.py` — `--margin_abs` (default 20 m),
  `build_facade_grid(margin_abs_x/z)` floor, frame.json `margin_abs`.
- `scratchpad/contact_sheet.py` (audit), `scratchpad/rerun_rectify.py` (in-place
  re-run, px_per_m reuse, `_pano_cache` fallback); `data/output/03_rectify/
  rerun_absmargin_summary.csv`.

Open follow-up: (a) the grazing-camera picker is the next real lever for stage 03;
(b) stages 04–08 at scale still pending the GPU box (the uni pool); (c) README + repo
cleanup for the GitHub push.

---

## 12. Recurring lessons

- **Don't blend cameras on deep/glass facades** — one clean exposure > a fused one.
- **A concept segmenter (SAM3) beats class-list SemanticSAM+CLIP** for "what is the
  facade" — it excludes sky/street and separates neighbours by construction.
- **Let geometry do only what geometry is good at** — the LoD2 outline is unreliable
  in *position* (offset) but reliable in *extent/width*; use `covers-outline`, not
  `inside-frac` alone, and clip attached parcels to the width.
- **Prefer class-agnostic geometry** (`vspan`) over enumerated prompts for occluders.
- **Widen the orthographic view, don't go perspective and don't fuse** — full context
  for the detector, still metric for texturing, no keystone, no smudges.
- **SAM3 cannot split attached same-style parcels** — no NMS/granularity knob;
  `building`/`house`/`facade` all return the same merged block. The LoD2 outline is
  the only separator, so it must be registered to the image (§13).
- **Register with a two-edge gate** — a fixed-width box is right only if BOTH edges
  hit boundaries; apply the shift only then, else keep raw. This fixes attached
  parcels (4959322) without regressing standalone/width-wrong buildings (MSH).
- **Texture the `-WallSurface.obj`, never the full building OBJ** — roof faces leak
  into wall clusters and displace/inflate the flat quad (§14). Combine roof+ground
  separately at export.
- **Reuse the extraction `frame.json` for the wall quad** — same base_poly/z-range
  guarantees the textured quad is co-located, original-height, and 1:1 with the
  texture. Don't re-derive geometry you already have.
- **Verify empirically** — every fix here came from looking at the actual output
  image (and the FZKViewer screenshots), not from assuming.
- **Detect openings on the crop the wall is textured from, then REPLAY the texture
  chain** — don't re-derive geometry. Running RF-DETR on `target_facade_crop.jpg`
  and replaying `crop_to_content→resize→deskew→UV→3D` puts openings exactly on the
  wall's own texture pixels (§18). Keep the replayed helpers identical to the
  texturer's.
- **SAM3 needs >4 GB for image inference** — it exceeds a 4 GB card outright
  (~4.56 GB); it only "fit" before via Windows sysmem-fallback. bf16 weights break
  its autocast; tiling doesn't help (fixed 1008²). Plan doors on CPU or a bigger GPU.
- **Match the representation to the detection quality** — coplanar semantic opening
  surfaces tolerate rough/overlapping masks; true hole-cutting (interior rings)
  needs clean, non-overlapping polygons first (§18).
- **The whole 06/07/08 chain is resolution-independent** — windows detect on the
  crop, the wall textures by crop→resize→deskew onto the LoD2 geometry, openings
  replay that chain. So one isolated crop per building carries through no matter the
  rectified tile's px/m, which is why reusing a prior SAM3 crop is safe (§19).
- **Big-facade rectification is a CPU-RAM hog, not just GPU** — single-mode holds all
  candidate float64 layers at once; a wide MSH grid (6106×3946 @ 40 px/m) peaks
  ~7.5 GB. Drop `--px_per_m` to shrink arrays (30 fits) — full wide context kept,
  harmless downstream (frame.json records px_per_m) (§19).
- **Don't assume the venv package is editable/complete** — the `D:\sam3\test` `sam3`
  is a COPY install that shipped without its `assets/`; `build_sam3_image_model()`
  can't find the BPE vocab until `sam3\assets\` is copied into `site-packages\assets\`
  (§19).
- **Discover coverage with vector tiles, not the image API** — Mapillary `/images`
  has no camera_type filter, so wide bbox scans page through ~50k mostly-flat images
  (ban risk); the `mly1_public` vector tiles carry `is_pano` and cost ~1 request per
  1.5 km tile, cached (§21). Pano-first (find panos → join to LoD2 footprints locally)
  beats building-first (query per building).
- **MVT geometry is Y-UP** — `mapbox_vector_tile.decode()` origin is bottom-left, so
  latitude maps from `south` upward; the y-down guess was off by ~a full tile (~790 m)
  and silently corrupted every pano→building match (§21). Verify coord transforms
  against a KNOWN id, not by eyeballing "looks near".
- **Never look a building up by filename on Windows** — case-only-different gml:ids
  (`…QMV`/`…QMv`) collide to one case-insensitive filename, so `building_<id>.gml`
  opens the WRONG building and every downstream stage runs on a footprint ~1 km away.
  Extract by the exact gml:id attribute (§23). This masqueraded as 5 "unobservable"
  failures that were actually clean facades.
- **Pick the single view by FRONTAL coverage, not proximity or raw coverage** —
  `cos_incidence/dist` lets a close sliver win (1/dist blows up); pure max-coverage
  lets a grazing edge-on smear win. `sum(cos_incidence)` over covered pixels balances
  both → the most head-on, widest view (§24). Same for the wall: pick the one a single
  camera covers best, not the widest (courtyard walls are wide but unseen).
- **An empty geofov CSV is a signal, not noise** — it means no camera sees the building
  (or, before §23, the wrong building was loaded). Detect it, skip rectify, record it,
  and clean the folder — don't let it silently produce a 0-camera rectify crash (§23).
- **Verify empirically, all the way to the pixels** — every fix here (heading offset,
  y-flip, camera metric, case collision) came from measuring true coordinates / looking
  at the actual rectified tile, not from trusting a coverage % or a "looks right".
- **A facade wall needs a HEIGHT floor, not just a width floor** — LoD2 tags
  full-facade-width thin strips (floor-slab / parapet edges, ~0.2 m tall) as
  `WallSurface`; a `cov×width` score picks the widest of these over the real facade
  and the tile collapses to ~14 px. These strips are near-VERTICAL (Newell nz≈0), so a
  normal-orientation check misses them — gate on z-span and score by covered AREA
  (`cov×width×height`) so band area is negligible (§28). Fix the calibrate picker the
  same way — overlay dots and the thin tile fail from the SAME root cause.
- **"360 panos" = 360° SPHERICAL, not a count** — a building with good coverage may
  have only 8–28 spherical panos; run the sweep with `--min_panos` low or it silently
  skips them (§29).
- **geofov's `buffer_dist` (50 m) is a hard visibility cutoff** — a set-back building
  whose nearest pano is >50 m returns an EMPTY geofov (looks like no-coverage) even
  with 100+ panos nearby; raise `--buffer_dist` for set-back candidates (§29). An empty
  geofov can mean "too far", not "unseen".
- **Big grids OOM on CPU RAM regardless of the wall-pick** — a genuine tall high-rise
  (96 m facade, margin-1.0 grid ~100 MP) exceeds the box at 30 px/m; drop `--px_per_m`
  (15 ≈ 27 MP fits). Size the grid to a megapixel budget, not a fixed px/m (§29).
- **Watch iterrows dtype coercion** — `df.iterrows()` upcasts an int64 id column to
  float when every column is numeric, so `str(pid)` gains a ".0" and file lookups miss;
  iterate the COLUMN, not the row (§27).
- **Give the margin an ABSOLUTE floor, not just a proportional one** — a purely
  proportional context margin (`margin_frac·dim`) collapses with the wall pick, so a
  wrong/thin/short pick renders a ~14 px sliver that hides WHY it failed. `--margin_abs`
  (floor of max(prop, abs), default 20 m) guarantees a full sky-to-ground scene on the
  wall plane, making the failure VISIBLE; tall buildings are untouched (their prop
  margin already exceeds the floor) (§30). Diagnosability is a first-class output.
- **Audit a city-scale rectify run with a contact sheet, sorted by picked-wall
  height** — 93 tiles are unreviewable one-by-one, and a coverage % lies (a grazing
  smear is "100 %"). One labelled montage surfaces every failure mode at once (§30).
- **A "100 % coverage" tile can still be garbage** — coverage is a fraction of the
  (possibly wrong/thin) grid; height-sorting + eyeballing catches the grazing smears
  and slab-band slivers that coverage happily reports as complete (§30).
- **Separate the fixable failure from the data-limited one** — after the margin fix the
  93 split into ~50 clean, ~15 oblique-recoverable, ~28 data-limited. Only the
  **grazing edge-on smears** are a CODE lever (camera selection); occluders (containers/
  kiosks), set-back, and genuinely short structures (viaducts/embankments) are data
  limits to FLAG, not "fix" (§30). Don't burn effort trying to code around missing data.
- **Reuse the existing frame.json's `px_per_m` when re-running** — a blanket px/m
  re-introduces the OOM on tall buildings (`pTk`=15) and needlessly rescales the
  originals (`4959322`=40); read each building's prior value so a logic-only re-run
  changes only the logic (§30).
- **Old `sweep`-tag panos live flat in `_pano_cache/`** — pre-§25 buildings have no
  per-building pano folder, so a folder-name lookup returns "missing-input"; fall back
  to the shared cache as `--pano_dir` (the rectifier reads pids from the geofov CSV, so
  a flat dir of all pids works) (§30).
</content>

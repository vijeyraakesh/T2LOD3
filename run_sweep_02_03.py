"""run_sweep_02_03.py -- batch driver: candidates.csv -> download -> geofov ->
rectify -> calibrate, for every building with >= --min_panos nearby panos.

Ban-safe / frugal:
  * panos are fetched BY ID (the pids discovered in candidates.csv) into ONE shared
    pano folder, so panos shared between neighbouring buildings download only once;
  * everything is RESUMABLE -- a building whose rectified tile already exists is
    skipped, and existing <pid>.jpg files are not re-downloaded;
  * --max_buildings hard-caps how many buildings a single run will process.

Stage 04+ (SAM3 facade isolation) is intentionally NOT run here -- it needs a GPU
this box doesn't have (see retrospective). This driver stops at a rectified tile +
calibration overlays per building, which is the data-gathering deliverable.
"""

import os
import sys
import csv
import copy
import shutil
import argparse
import subprocess
import xml.etree.ElementTree as ET

# This script lives at the T2LOD3 root, so every stage script is located relative
# to __file__ -- the tree runs from any checkout, on any machine.
T2 = os.path.dirname(os.path.abspath(__file__))

# Interpreter for the child stages. 01/02/03 all run in the SAME venv as this
# driver, so sys.executable is the right default; T2LOD3_PYTHON (or --python)
# overrides it when driving from a different interpreter.
PY = os.environ.get("T2LOD3_PYTHON") or sys.executable

DL = os.path.join(T2, "01_download_metadata", "download_metadata_mapillary.py")
GEO = os.path.join(T2, "02_run_geofov_cal", "run_geofov.py")
GEO_CWD = os.path.join(T2, "02_run_geofov_cal")
RECT = os.path.join(T2, "03_rectify", "model_guided_rectifier.py")
CALIB = os.path.join(T2, "03_rectify", "diagnostics", "calibrate_projection.py")
CALIB_CWD = os.path.join(T2, "03_rectify", "diagnostics")

ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

sys.path.insert(0, os.path.join(T2, "01_download_metadata"))
from split_citygml import NAMESPACES_1_0, NAMESPACES_2_0  # noqa: E402

GML_ID = "{http://www.opengis.net/gml}id"


def extract_building_by_id(tile_root, bid, out_gml):
    """Write ONLY the building whose Building/@gml:id == bid (CASE-SENSITIVE) as a
    valid single-building CityGML.

    Replaces split_citygml()'s filename-based lookup, which is unsafe on Windows:
    two ids differing only in case (e.g. ...QMV vs ...QMv) collide to the same
    case-insensitive filename, so `building_<id>.gml` opened the WRONG building and
    geofov ran on a footprint ~1 km from the panos. Matching the gml:id attribute
    directly is exact. Returns True if written.
    """
    core_ns = "http://www.opengis.net/citygml/1.0"
    if tile_root.tag.startswith('{'):
        det = tile_root.tag.split('}', 1)[0][1:]
        core_ns = ("http://www.opengis.net/citygml/2.0" if "2.0" in det
                   else "http://www.opengis.net/citygml/1.0")
    target_ns = NAMESPACES_2_0 if "2.0" in core_ns else NAMESPACES_1_0

    member = None
    for m in tile_root.findall('.//{*}cityObjectMember'):
        b = m.find('.//{*}Building')
        if b is not None and b.get(GML_ID) == bid:
            member = m
            break
    if member is None:
        return False

    for pfx, uri in target_ns.items():
        ET.register_namespace(pfx, uri)
    mc = copy.deepcopy(member)
    new_root = ET.Element(f"{{{core_ns}}}CityModel")
    used = {core_ns}
    for el in mc.iter():
        if el.tag.startswith('{'):
            used.add(el.tag.split('}', 1)[0][1:])
        for a in el.attrib:
            if a.startswith('{'):
                used.add(a.split('}', 1)[0][1:])
    for pfx, uri in target_ns.items():
        if uri not in used:
            new_root.set(f"xmlns:{pfx}", uri)
    new_root.append(mc)
    ET.ElementTree(new_root).write(out_gml, encoding='utf-8', xml_declaration=True)
    return True


def csv_has_data(path):
    """True if a CSV exists and has at least one data row beyond the header."""
    if not os.path.exists(path):
        return False
    with open(path, encoding='utf-8') as f:
        next(f, None)
        return any(line.strip() for line in f)


def run(cmd, cwd=None):
    """Run a stage; return (ok, tail_of_output)."""
    p = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    return p.returncode == 0, out


def main():
    global PY
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--token", default=os.environ.get("MAPILLARY_TOKEN"))
    ap.add_argument("--lod2_dir", required=True, help="HAMBURG_LOD2 tiles (for splitting).")
    ap.add_argument("--out_root", default=os.path.join(T2, "data", "output"))
    ap.add_argument("--python", default=PY,
                    help="Interpreter for the child stages (default: the one "
                         "running this driver, or $T2LOD3_PYTHON).")
    ap.add_argument("--tag", default="sweep", help="Sub-folder tag under each stage output.")
    ap.add_argument("--min_panos", type=int, default=20)
    ap.add_argument("--max_buildings", type=int, default=40, help="Hard cap per run.")
    ap.add_argument("--px_per_m", type=float, default=30.0, help="Lower = less RAM (batch safe).")
    ap.add_argument("--margin_frac", type=float, default=1.0)
    ap.add_argument("--max_grazing", type=float, default=88.0)
    ap.add_argument("--max_cam_dist", type=float, default=120.0)
    ap.add_argument("--force_rectify", action="store_true",
                    help="Re-run rectify even if a tile exists (reuses cached "
                         "download/geofov). Use after changing rectifier logic.")
    ap.add_argument("--recheck", action="store_true",
                    help="Ignore the persistent no-coverage skip-list and re-test "
                         "those buildings (e.g. after fixing extraction/geofov).")
    args = ap.parse_args()
    if not args.token:
        ap.error("No token. Pass --token or set MAPILLARY_TOKEN.")
    PY = args.python

    with open(args.candidates, newline="", encoding="utf-8") as f:
        cands = [r for r in csv.DictReader(f) if int(r["n_panos"]) >= args.min_panos]
    cands = cands[:args.max_buildings]

    # per-building pano folders under <tag>/<building_id>/, deduped by a shared cache
    dl_root = os.path.join(args.out_root, "01_download_metadata")
    panos_root = os.path.join(dl_root, args.tag)          # <tag>/<bid>/<pid>.jpg + metadata.csv
    pano_cache = os.path.join(dl_root, "_pano_cache")      # shared dedup cache
    in_root = os.path.join(T2, "data", "input", args.tag)
    geo_root = os.path.join(args.out_root, "02_run_geofov_cal")
    rect_root = os.path.join(args.out_root, "03_rectify")
    for d in (panos_root, pano_cache, in_root):
        os.makedirs(d, exist_ok=True)

    # persistent no-coverage skip-list: buildings a prior run proved have no camera
    # sees them. Skip them entirely (no re-download/geofov/rectify) unless --recheck.
    skip_path = os.path.join(rect_root, f"{args.tag}_no_coverage.csv")
    no_cov = set()
    if os.path.exists(skip_path) and not args.recheck:
        with open(skip_path, encoding="utf-8") as f:
            no_cov = {ln.strip() for ln in f if ln.strip()}
    before = len(cands)
    cands = [c for c in cands if c["building_id"] not in no_cov]
    print(f"{len(cands)} building(s) with >= {args.min_panos} panos "
          f"(cap {args.max_buildings}; {before - len(cands)} skipped as known no-coverage)")

    split_cache = {}   # tile_file -> parsed tile root
    summary = []
    for i, c in enumerate(cands, 1):
        bid = c["building_id"]
        tile = c["tile_file"]
        pids = c["pano_pids"].split()
        rect_dir = os.path.join(rect_root, f"rectify_{bid}")
        tile_out = os.path.join(rect_dir, f"{bid}_facade_rectified.jpg")
        print(f"\n[{i}/{len(cands)}] {bid}  tile={tile}  panos={len(pids)}")
        if os.path.exists(tile_out) and not args.force_rectify:
            print("  already rectified -> skip")
            summary.append((bid, "skip(done)", len(pids), ""))
            continue

        # 1) building GML: extract by EXACT gml:id from the tile (always, so a
        #    corrected footprint overwrites any earlier wrong-case extraction).
        if tile not in split_cache:            # split_cache now holds parsed roots
            try:
                split_cache[tile] = ET.parse(os.path.join(args.lod2_dir, tile)).getroot()
            except Exception as e:
                print(f"  tile parse failed: {e}")
                summary.append((bid, "split-fail", len(pids), str(e)[:80]))
                continue
        bdir = os.path.join(in_root, bid)
        os.makedirs(bdir, exist_ok=True)
        gml = os.path.join(bdir, f"{bid}.gml")
        if not extract_building_by_id(split_cache[tile], bid, gml):
            print("  building id not found in tile")
            summary.append((bid, "gml-missing", len(pids), ""))
            continue

        # 2) download this building's panos BY ID into ITS OWN folder <tag>/<bid>/,
        #    deduped via the shared cache (skip if metadata.csv already present).
        pdir = os.path.join(panos_root, bid)
        os.makedirs(pdir, exist_ok=True)
        meta_csv = os.path.join(pdir, "metadata.csv")
        if os.path.exists(meta_csv):
            print("  panos meta cached -> skip download")
        else:
            ok, out = run([PY, DL, "--token", args.token, "--pids", *pids,
                           "--out", pdir, "--cache_dir", pano_cache,
                           "--csv_name", "metadata.csv", "--location", "Hamburg, Germany"])
            if not ok or not os.path.exists(meta_csv):
                print("  download failed"); print(out[-400:])
                summary.append((bid, "download-fail", len(pids), out[-120:])); continue

        # 3) geofov -- re-run if missing OR empty (an empty cache means an earlier
        #    wrong-case footprint saw no cameras; the corrected GML may now work).
        geo_dir = os.path.join(geo_root, f"geofov_{bid}")
        geo_csv = os.path.join(geo_dir, f"geofov_{bid}.csv")
        if csv_has_data(geo_csv):
            print("  geofov cached -> skip")
        else:
            ok, out = run([PY, GEO, "--meta", meta_csv, "--buildings_dir", bdir,
                           "--out", geo_dir, "--building_id", bid], cwd=GEO_CWD)
            if not ok or not os.path.exists(geo_csv):
                print("  geofov failed"); print(out[-400:])
                summary.append((bid, "geofov-fail", len(pids), out[-120:])); continue

        # No cameras actually see this building -> genuinely no coverage. Record it
        # (so future runs skip it) and clean the empty geofov folder; don't rectify.
        if not csv_has_data(geo_csv):
            print("  geofov empty -> no coverage (skip rectify, cleaned)")
            no_cov.add(bid)
            shutil.rmtree(geo_dir, ignore_errors=True)
            summary.append((bid, "no-coverage", len(pids), "")); continue

        # 4) rectify (wide single best-view)
        ok, out = run([PY, "-u", RECT, "--gml", gml, "--pano_dir", pdir,
                       "--meta", geo_csv, "--building_id", bid, "--out", rect_dir,
                       "--fuse_mode", "single", "--margin_frac", str(args.margin_frac),
                       "--max_grazing", str(args.max_grazing),
                       "--max_cam_dist", str(args.max_cam_dist),
                       "--px_per_m", str(args.px_per_m), "--no_debug"])
        if not ok or not os.path.exists(tile_out):
            print("  rectify failed"); print(out[-500:])
            summary.append((bid, "rectify-fail", len(pids), out[-200:])); continue
        # pull the coverage/best line for the log
        cov = next((l for l in out.splitlines() if "Overall coverage" in l), "")
        best = next((l for l in out.splitlines() if "best =" in l), "")

        # 5) calibrate overlays
        cal_dir = os.path.join(rect_dir, "calibrate")
        os.makedirs(cal_dir, exist_ok=True)
        run([PY, CALIB, "--gml", gml, "--pano_dir", pdir,
             "--meta", geo_csv, "--batch", "--out", cal_dir], cwd=CALIB_CWD)

        print(f"  OK  {cov.strip()}  {best.strip()}")
        summary.append((bid, "ok", len(pids), f"{cov.strip()} | {best.strip()}"))

    # persist the no-coverage skip-list (union of prior + this run)
    if no_cov:
        with open(skip_path, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(no_cov)) + "\n")

    # summary
    log = os.path.join(args.out_root, "03_rectify", f"{args.tag}_summary.csv")
    with open(log, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["building_id", "status", "n_panos", "detail"])
        w.writerows(summary)
    ok_n = sum(1 for s in summary if s[1] == "ok")
    done_n = sum(1 for s in summary if s[1].startswith("skip"))
    nocov_n = sum(1 for s in summary if s[1] == "no-coverage")
    print(f"\n=== SWEEP DONE: {ok_n} rectified, {done_n} already done, "
          f"{nocov_n} no-coverage, "
          f"{len(summary)-ok_n-done_n-nocov_n} failed. Log -> {log}")


if __name__ == "__main__":
    main()

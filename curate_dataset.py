"""curate_dataset.py -- collect the clean rectified facades into a tidy dataset.

Pulls, for each building that rectified at >= --coverage_min coverage, the metric
facade tile + its frame sidecar + one calibration overlay into
  <out>/<building_id>/{facade.jpg, frame.json, calibrate.jpg}
and writes <out>/manifest.csv indexing them. Failures / low-coverage are left out.
"""
import os
import csv
import re
import json
import glob
import shutil
import argparse


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True, help="<tag>_summary.csv from the sweep.")
    ap.add_argument("--candidates", required=True, help="candidates.csv (for tile/centroid/panos).")
    ap.add_argument("--rect_root", required=True, help="03_rectify output root (rectify_<bid>/).")
    ap.add_argument("--out", required=True, help="Dataset output folder.")
    ap.add_argument("--coverage_min", type=float, default=99.0,
                    help="Minimum rectified coverage %% to include (default 99).")
    args = ap.parse_args()

    cand = {r["building_id"]: r
            for r in csv.DictReader(open(args.candidates, encoding="utf-8"))}
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for r in csv.DictReader(open(args.summary, encoding="utf-8")):
        bid, status, detail = r["building_id"], r["status"], r["detail"]
        if status != "ok":
            continue
        m = re.search(r"coverage: ([\d.]+)%", detail)
        cov = float(m.group(1)) if m else 0.0
        if cov < args.coverage_min:
            continue
        rect_dir = os.path.join(args.rect_root, f"rectify_{bid}")
        facade = os.path.join(rect_dir, f"{bid}_facade_rectified.jpg")
        frame = os.path.join(rect_dir, f"{bid}_frame.json")
        if not (os.path.exists(facade) and os.path.exists(frame)):
            print(f"  skip {bid}: missing facade/frame")
            continue

        bdir = os.path.join(args.out, bid)
        os.makedirs(bdir, exist_ok=True)
        shutil.copyfile(facade, os.path.join(bdir, "facade.jpg"))
        shutil.copyfile(frame, os.path.join(bdir, "frame.json"))

        # best camera's calibration overlay (from the "best = <pid>" log line)
        bm = re.search(r"best = (\w+)", detail)
        best_pid = bm.group(1) if bm else None
        cal_src = os.path.join(rect_dir, "calibrate", f"calib_{best_pid}.jpg") if best_pid else None
        if not (cal_src and os.path.exists(cal_src)):
            cals = glob.glob(os.path.join(rect_dir, "calibrate", "calib_*.jpg"))
            cal_src = cals[0] if cals else None
        if cal_src:
            shutil.copyfile(cal_src, os.path.join(bdir, "calibrate.jpg"))

        fr = json.load(open(frame, encoding="utf-8"))
        c = cand.get(bid, {})
        rows.append({
            "building_id": bid,
            "tile_file": c.get("tile_file", ""),
            "coverage_pct": cov,
            "wall_width_m": round(fr.get("total_len", 0), 1),
            "z_min": fr.get("zmin"), "z_max": fr.get("zmax"),
            "px_per_m": fr.get("px_per_m"),
            "n_panos": c.get("n_panos", ""),
            "centroid_lon": c.get("centroid_lon", ""),
            "centroid_lat": c.get("centroid_lat", ""),
            "best_pid": best_pid or "",
        })

    fields = ["building_id", "tile_file", "coverage_pct", "wall_width_m", "z_min",
              "z_max", "px_per_m", "n_panos", "centroid_lon", "centroid_lat", "best_pid"]
    with open(os.path.join(args.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"curated {len(rows)} building(s) -> {args.out}\\  (manifest.csv)")


if __name__ == "__main__":
    main()

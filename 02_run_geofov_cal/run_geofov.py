import os
import argparse
import pandas as pd
from geofov_utils import (
    load_buildings,
    run_fov_processing,
    plot_building_rays
)

def main():
    ap = argparse.ArgumentParser(description="Compute per-camera geometric FOV of a "
                                             "building from panorama metadata + LoD2 GML.")
    ap.add_argument('--meta', required=True, help="Panorama metadata CSV (pid,lat,lng,degree,...).")
    ap.add_argument('--buildings_dir', required=True, help="Folder of LoD2 building GML(s).")
    ap.add_argument('--out', required=True, help="Output folder for the geofov CSV + ray plots.")
    ap.add_argument('--building_id', default=None,
                    help="Name the geofov CSV geofov_<building_id>.csv (default: folder basename).")
    ap.add_argument('--crs', default='EPSG:25832', help="Projected CRS of the LoD2 model.")
    ap.add_argument('--buffer_dist', type=float, default=50.0,
                    help="Only compute FOV for buildings within this many metres of a camera.")
    args = ap.parse_args()

    meta_csv = args.meta
    buildings_dir = args.buildings_dir
    output_dir = args.out
    crs = args.crs
    buffer_dist = args.buffer_dist
    bid = args.building_id or os.path.basename(os.path.normpath(buildings_dir))
    output_csv = os.path.join(output_dir, f'geofov_{bid}.csv')

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(meta_csv)
    buildings = load_buildings(buildings_dir)
    if not buildings:
        print("No building data, exiting.")
        return

    print("Starting FOV computation...")
    run_fov_processing(df, buildings, crs, buffer_dist, output_csv)
    print("Plotting building rays...")
    plot_building_rays(output_csv, buildings_dir, crs, output_dir)
    print("Done.")

if __name__ == '__main__':
    main()

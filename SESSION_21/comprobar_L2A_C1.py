
from pathlib import Path

import numpy as np
import rasterio


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

L2A_DIR = PROJECT_DIR / "data" / "images_l2a_c1_mt_1"
L1C_DIR = PROJECT_DIR / "data" / "images_l1c_mt_1"

L2A_PREFIX = "S2B_T31TDF_20261127T104907_L2A"
L1C_PREFIX = "S2B_31TDF_20261127_0_L1C"

BANDS = ["blue", "green", "red", "nir"]


# ============================================================
# AUXILIARY FUNCTIONS
# ============================================================

def get_band_file(directory, prefix, band):
    path = directory / f"{prefix}_{band}.tif"

    if not path.exists():
        raise FileNotFoundError(
            f"No se ha encontrado el archivo:\n{path}"
        )

    return path


def inspect_raster(path):
    with rasterio.open(path) as src:
        data = src.read(1, masked=True)
        valid = data.compressed()

        if valid.size == 0:
            minimum = maximum = mean = np.nan
        else:
            minimum = float(np.min(valid))
            maximum = float(np.max(valid))
            mean = float(np.mean(valid))

        return {
            "crs": src.crs,
            "width": src.width,
            "height": src.height,
            "transform": src.transform,
            "bounds": src.bounds,
            "resolution": src.res,
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
            "scale": src.scales[0],
            "offset": src.offsets[0],
            "valid_pixels": int(valid.size),
            "minimum": minimum,
            "maximum": maximum,
            "mean": mean,
        }


def same_grid(info_a, info_b):
    same_crs = info_a["crs"] == info_b["crs"]
    same_size = (
        info_a["width"] == info_b["width"]
        and info_a["height"] == info_b["height"]
    )
    same_transform = all(
        abs(a - b) < 1e-8
        for a, b in zip(
            info_a["transform"],
            info_b["transform"]
        )
    )

    return same_crs and same_size and same_transform


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("CHECKING SENTINEL-2 L2A COLLECTION 1 AND L1C")
    print("=" * 65)

    print(f"\nL2A directory: {L2A_DIR}")
    print(f"L1C directory: {L1C_DIR}")

    all_grids_match = True

    for band in BANDS:

        print("\n" + "-" * 65)
        print(f"BAND: {band.upper()}")
        print("-" * 65)

        l2a_path = get_band_file(
            L2A_DIR, L2A_PREFIX, band
        )
        l1c_path = get_band_file(
            L1C_DIR, L1C_PREFIX, band
        )

        l2a = inspect_raster(l2a_path)
        l1c = inspect_raster(l1c_path)

        print("\nL2A COLLECTION 1:")
        print(f"  CRS:            {l2a['crs']}")
        print(f"  Dimensions:     {l2a['width']} x {l2a['height']}")
        print(f"  Resolution:    {l2a['resolution']}")
        print(f"  NoData:         {l2a['nodata']}")
        print(f"  Scale:          {l2a['scale']}")
        print(f"  Offset:         {l2a['offset']}")
        print(f"  Valid pixels:   {l2a['valid_pixels']}")
        print(f"  DN minimum:     {l2a['minimum']:.2f}")
        print(f"  DN maximum:     {l2a['maximum']:.2f}")
        print(f"  DN mean:        {l2a['mean']:.2f}")

        print("\nL1C:")
        print(f"  CRS:            {l1c['crs']}")
        print(f"  Dimensions:     {l1c['width']} x {l1c['height']}")
        print(f"  Resolution:    {l1c['resolution']}")
        print(f"  NoData:         {l1c['nodata']}")
        print(f"  Scale:          {l1c['scale']}")
        print(f"  Offset:         {l1c['offset']}")
        print(f"  Valid pixels:   {l1c['valid_pixels']}")
        print(f"  DN minimum:     {l1c['minimum']:.2f}")
        print(f"  DN maximum:     {l1c['maximum']:.2f}")
        print(f"  DN mean:        {l1c['mean']:.2f}")

        grid_match = same_grid(l2a, l1c)

        print("\nGRID COMPARISON:")
        print(f"  Same CRS:       {l2a['crs'] == l1c['crs']}")
        print(
            "  Same dimensions: "
            f"{l2a['width'] == l1c['width'] and l2a['height'] == l1c['height']}"
        )
        print(f"  Same transform: {grid_match}")

        if not grid_match:
            all_grids_match = False

    print("\n" + "=" * 65)
    print("FINAL RESULT")
    print("=" * 65)

    print(
        "L2A scale and offset correct:",
        all(
            abs(inspect_raster(
                get_band_file(L2A_DIR, L2A_PREFIX, band)
            )["scale"] - 0.0001) < 1e-10
            and abs(inspect_raster(
                get_band_file(L2A_DIR, L2A_PREFIX, band)
            )["offset"] - (-0.1)) < 1e-10
            for band in BANDS
        )
    )

    print("All L2A and L1C grids match:", all_grids_match)

    if all_grids_match:
        print(
            "\nThe bands can be compared pixel by pixel "
            "without spatial resampling."
        )
    else:
        print(
            "\nWARNING: At least one band has a different grid. "
            "We must align the rasters before comparing them."
        )


if __name__ == "__main__":
    main()

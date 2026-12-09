
from pathlib import Path
import numpy as np
import rasterio

# ==========================================
# 1. PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

L1C_DIR = PROJECT_DIR / "data" / "images_l1c_mt_1"
L2A_DIR = PROJECT_DIR / "data" / "images_mt_1"

SCENE_L1C = "S2B_31TDF_20261127_0_L1C"
SCENE_L2A = "S2B_31TDF_20261127_0_L2A"

BANDS_L1C = ["blue", "green", "red", "nir"]


# ==========================================
# 2. FUNCTION TO INSPECT RASTERS
# ==========================================

def inspect_raster(path):

    if not path.exists():
        print(f"ERROR: Missing file: {path}")
        return

    print("\nFile:", path.name)

    with rasterio.open(path) as src:

        data = src.read(1, masked=True)
        valid = data.compressed()

        print("CRS:", src.crs)
        print("Dimensions:", src.width, "x", src.height)
        print("Resolution:", src.res)
        print("Data type:", src.dtypes[0])
        print("NoData:", src.nodata)
        print("Scales:", src.scales)
        print("Offsets:", src.offsets)
        print("Bounds:", src.bounds)
        print("Transform:", src.transform)

        if valid.size > 0:
            print("Valid pixels:", valid.size)
            print("Minimum:", float(valid.min()))
            print("Maximum:", float(valid.max()))
            print("Mean:", float(valid.mean()))
        else:
            print("WARNING: No valid pixels")


# ==========================================
# 3. INSPECT L1C BANDS
# ==========================================

print("\n========================================")
print("SENTINEL-2 L1C")
print("========================================")

for band in BANDS_L1C:

    path = L1C_DIR / f"{SCENE_L1C}_{band}.tif"
    inspect_raster(path)


# ==========================================
# 4. INSPECT L2A BANDS
# ==========================================

print("\n========================================")
print("SENTINEL-2 L2A")
print("========================================")

for band in ["green", "nir"]:

    path = L2A_DIR / f"{SCENE_L2A}_{band}.tif"
    inspect_raster(path)


print("\n========================================")
print("INSPECTION COMPLETED")
print("========================================")

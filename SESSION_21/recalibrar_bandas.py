
from pathlib import Path
import pandas as pd
import numpy as np
import rasterio
from rasterio.transform import Affine
from pyproj import Transformer

# ==========================================
# 1. CONFIGURATION
# ==========================================

# Automatic project paths (no user-specific paths)
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

BANDS_DIR = PROJECT_DIR / "data" / "images_mt_1"
CSV_DIST = BASE_DIR / "distancies_equip.csv"

OUTPUT_DIR = BASE_DIR / "Data" / "L2A_geometric_corrected"

# CRS used to calculate the GNSS displacement
CRS_CAL = "EPSG:25831"

# Sentinel-2 scene
SCENE_ID = "S2B_31TDF_20261127_0_L2A"

BANDS = ["green", "nir"]


# ==========================================
# 2. READ GEOMETRIC DISPLACEMENT
# ==========================================

if not CSV_DIST.exists():
    raise FileNotFoundError(f"Missing file: {CSV_DIST}")

df = pd.read_csv(CSV_DIST)

if df.empty or not {"dx_m", "dy_m"}.issubset(df.columns):
    raise ValueError("The distance CSV is empty or lacks dx_m/dy_m.")

DX = float(df["dx_m"].mean())
DY = float(df["dy_m"].mean())

if not np.isfinite([DX, DY]).all():
    raise ValueError("Invalid geometric displacement values.")

print("======================================")
print("GEOMETRIC CORRECTION OF L2A BANDS")
print("======================================")
print(f"Points used: {len(df)}")
print(f"Mean DX: {DX:.3f} m")
print(f"Mean DY: {DY:.3f} m")


# ==========================================
# 3. CHECK INPUT FILES
# ==========================================

input_files = {
    band: BANDS_DIR / f"{SCENE_ID}_{band}.tif"
    for band in BANDS
}

for band, path in input_files.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing {band} band: {path}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 4. CALCULATE SHIFT IN NATIVE CRS
# ==========================================

with rasterio.open(input_files["green"]) as green_src:

    with rasterio.open(input_files["nir"]) as nir_src:

        if green_src.crs != nir_src.crs:
            raise ValueError("Green and NIR have different CRS.")

        if green_src.width != nir_src.width or green_src.height != nir_src.height:
            raise ValueError("Green and NIR have different dimensions.")

        if not green_src.transform.almost_equals(nir_src.transform):
            raise ValueError("Green and NIR have different transforms.")

        source_crs = green_src.crs

        # Transform coordinates between the native band CRS
        # and the calibration CRS.
        to_calibration = Transformer.from_crs(
            source_crs, CRS_CAL, always_xy=True
        )

        from_calibration = Transformer.from_crs(
            CRS_CAL, source_crs, always_xy=True
        )

        # Centre of the original raster
        x0, y0 = green_src.transform * (
            green_src.width / 2,
            green_src.height / 2
        )

        # Convert centre to calibration CRS
        xu, yu = to_calibration.transform(x0, y0)

        # Apply the opposite displacement
        xc, yc = from_calibration.transform(
            xu - DX,
            yu - DY
        )

        # Translation in the native raster CRS
        sx = xc - x0
        sy = yc - y0

        new_transform = (
            Affine.translation(sx, sy) * green_src.transform
        )

        print(f"\nNative CRS: {source_crs}")
        print(f"Applied shift X: {sx:.3f} m")
        print(f"Applied shift Y: {sy:.3f} m")


# ==========================================
# 5. SAVE CORRECTED BANDS
# ==========================================

for band, input_path in input_files.items():

    output_path = OUTPUT_DIR / (
        f"{SCENE_ID}_{band}_geometric_corrected.tif"
    )

    with rasterio.open(input_path) as src:

        profile = src.profile.copy()
        profile.update(transform=new_transform)

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(src.read())
            dst.update_tags(**src.tags())

    print(f"Generated: {output_path}")


print("\n======================================")
print("GEOMETRIC CORRECTION COMPLETED")
print("Original bands have NOT been modified.")
print("======================================")

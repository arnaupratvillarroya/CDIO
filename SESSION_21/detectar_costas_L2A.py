
from pathlib import Path
import numpy as np
import rasterio
from scipy.ndimage import convolve

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

SCENARIOS = {
    "A_L2A_original": BASE_DIR / "Results" / "A_L2A_original",
    "B_L2A_geometric": BASE_DIR / "Results" / "B_L2A_geometric"
}

# 8-neighbour connectivity
KERNEL = np.array([
    [1, 1, 1],
    [1, 0, 1],
    [1, 1, 1]
], dtype=np.uint8)

NODATA_OUTPUT = 255


# ==========================================
# 2. PROCESS EACH SCENARIO
# ==========================================

for name, folder in SCENARIOS.items():

    ndwi_path = folder / "NDWI.tif"

    if not ndwi_path.exists():
        raise FileNotFoundError(f"Missing NDWI: {ndwi_path}")

    print("\n========================================")
    print(f"PROCESSING: {name}")
    print("========================================")

    with rasterio.open(ndwi_path) as src:

        ndwi = src.read(1)
        valid = (
            (src.dataset_mask() > 0)
            & np.isfinite(ndwi)
        )

        if src.nodata is not None:
            valid &= ndwi != src.nodata

        if not np.any(valid):
            raise ValueError(f"No valid pixels in {ndwi_path}")

        # ----------------------------------
        # Waterbody detection
        # ----------------------------------

        waterbody = valid & (ndwi > 0)
        land = valid & (ndwi <= 0)

        # ----------------------------------
        # Coastline detection
        # ----------------------------------

        # Count valid land neighbours around each pixel
        land_neighbours = convolve(
            land.astype(np.uint8),
            KERNEL,
            mode="constant",
            cval=0
        )

        # A coastline pixel is a water pixel
        # with at least one valid land neighbour.
        coastline = waterbody & (land_neighbours > 0)

        # ----------------------------------
        # Save results
        # ----------------------------------

        profile = src.profile.copy()

        profile.update(
            dtype="uint8",
            count=1,
            nodata=NODATA_OUTPUT,
            compress="lzw"
        )

        water_output = np.full(
            ndwi.shape,
            NODATA_OUTPUT,
            dtype=np.uint8
        )

        coast_output = np.full(
            ndwi.shape,
            NODATA_OUTPUT,
            dtype=np.uint8
        )

        water_output[valid] = waterbody[valid].astype(np.uint8)
        coast_output[valid] = coastline[valid].astype(np.uint8)

        water_path = folder / "Waterbody.tif"
        coast_path = folder / "Coastline.tif"

        with rasterio.open(water_path, "w", **profile) as dst:
            dst.write(water_output, 1)

        with rasterio.open(coast_path, "w", **profile) as dst:
            dst.write(coast_output, 1)

        water_count = np.count_nonzero(waterbody)
        coast_count = np.count_nonzero(coastline)
        valid_count = np.count_nonzero(valid)

        print(f"Valid pixels: {valid_count}")
        print(f"Water pixels: {water_count}")
        print(f"Water percentage: {100 * water_count / valid_count:.2f}%")
        print(f"Coastline pixels: {coast_count}")
        print(f"Saved: {water_path}")
        print(f"Saved: {coast_path}")


print("\n========================================")
print("L2A WATERBODY AND COASTLINE COMPLETED")
print("========================================")

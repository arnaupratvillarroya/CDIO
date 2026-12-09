
from pathlib import Path

import cv2
import numpy as np
import rasterio


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

INPUT_DIR = PROJECT_DIR / "data" / "images_l2a_c1_mt_1"
RESULT_DIR = BASE_DIR / "Results" / "A_L2A_original"

PREFIX = "S2B_T31TDF_20261127T104907_L2A"

GREEN_FILE = INPUT_DIR / f"{PREFIX}_green.tif"
NIR_FILE = INPUT_DIR / f"{PREFIX}_nir.tif"
NDWI_FILE = RESULT_DIR / "NDWI.tif"


# ============================================================
# PARAMETERS
# ============================================================

SIGMA_COLOR = 0.1
SIGMA_SPACE = 2


# ============================================================
# FUNCTIONS
# ============================================================

def read_reflectance(path):

    with rasterio.open(path) as src:

        dn = src.read(1).astype(np.float32)

        scale = src.scales[0]
        offset = src.offsets[0]

        valid = src.dataset_mask() > 0

        if src.nodata is not None:
            valid &= dn != src.nodata

        reflectance = dn * scale + offset

    return reflectance, valid


def denoise(image, valid):

    image_filter = image.copy()
    image_filter[~valid] = 0.0

    return cv2.bilateralFilter(
        image_filter,
        d=0,
        sigmaColor=SIGMA_COLOR,
        sigmaSpace=SIGMA_SPACE
    )


def print_percentage(label, count, total):

    percentage = 100 * count / total if total else 0

    print(
        f"{label}: {count} pixels "
        f"({percentage:.5f}%)"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("NDWI DIAGNOSTIC")
    print("=" * 60)

    for path in [GREEN_FILE, NIR_FILE, NDWI_FILE]:
        if not path.exists():
            raise FileNotFoundError(
                f"File not found:\n{path}"
            )

    # Read reflectance
    green, valid_green = read_reflectance(GREEN_FILE)
    nir, valid_nir = read_reflectance(NIR_FILE)

    valid = valid_green & valid_nir

    # Apply the same denoising as in the NDWI calculation
    green_filtered = denoise(green, valid)
    nir_filtered = denoise(nir, valid)

    # Calculate NDWI again
    denominator = green_filtered + nir_filtered

    valid_ndwi = valid & (np.abs(denominator) > 1e-8)

    ndwi = np.full(
        green.shape,
        np.nan,
        dtype=np.float32
    )

    ndwi[valid_ndwi] = (
        (green_filtered[valid_ndwi] - nir_filtered[valid_ndwi])
        / denominator[valid_ndwi]
    )

    # Read the saved NDWI for comparison
    with rasterio.open(NDWI_FILE) as src:
        saved = src.read(1)
        saved_valid = src.dataset_mask() > 0
        saved_valid &= saved != src.nodata

    print("\nPIXEL COUNTS")
    print("-" * 60)

    total = np.count_nonzero(valid_ndwi)
    print(f"Valid NDWI pixels: {total}")

    print_percentage(
        "Negative Green reflectance",
        np.count_nonzero(green_filtered[valid] < 0),
        np.count_nonzero(valid)
    )

    print_percentage(
        "Negative NIR reflectance",
        np.count_nonzero(nir_filtered[valid] < 0),
        np.count_nonzero(valid)
    )

    print_percentage(
        "NDWI greater than 1",
        np.count_nonzero(ndwi[valid_ndwi] > 1),
        total
    )

    print_percentage(
        "NDWI lower than -1",
        np.count_nonzero(ndwi[valid_ndwi] < -1),
        total
    )

    print_percentage(
        "Denominator less than or equal to zero",
        np.count_nonzero(denominator[valid] <= 0),
        np.count_nonzero(valid)
    )

    print_percentage(
        "Denominator between -0.01 and 0.01",
        np.count_nonzero(
            np.abs(denominator[valid]) < 0.01
        ),
        np.count_nonzero(valid)
    )

    print("\nNDWI STATISTICS")
    print("-" * 60)

    print(f"Minimum: {np.nanmin(ndwi):.6f}")
    print(f"Maximum: {np.nanmax(ndwi):.6f}")
    print(f"Mean:    {np.nanmean(ndwi):.6f}")
    print(f"Median:  {np.nanmedian(ndwi):.6f}")

    print("\nSAVED FILE COMPARISON")
    print("-" * 60)

    common = valid_ndwi & saved_valid

    difference = np.abs(
        ndwi[common] - saved[common]
    )

    print(f"Common pixels: {np.count_nonzero(common)}")
    print(
        "Maximum difference:",
        f"{np.max(difference):.10f}"
    )

    print("\n" + "=" * 60)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()


from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.transform import Affine


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

INPUT_DIR = PROJECT_DIR / "data" / "images_l2a_c1_mt_1"

OUTPUT_A = BASE_DIR / "Results" / "A_L2A_original"
OUTPUT_B = BASE_DIR / "Results" / "B_L2A_geometric"

PREFIX = "S2B_T31TDF_20261127T104907_L2A"

GREEN_FILE = INPUT_DIR / f"{PREFIX}_green.tif"
NIR_FILE = INPUT_DIR / f"{PREFIX}_nir.tif"


# ============================================================
# PARAMETERS
# ============================================================

# Bilateral denoising parameters
SIGMA_COLOR = 0.1
SIGMA_SPACE = 2

# Geometric correction obtained previously
SHIFT_X = -7.032
SHIFT_Y = 3.897

# Output NoData
OUTPUT_NODATA = -9999.0


# ============================================================
# FUNCTIONS
# ============================================================

def check_files():

    if not GREEN_FILE.exists():
        raise FileNotFoundError(
            f"Green band not found:\n{GREEN_FILE}"
        )

    if not NIR_FILE.exists():
        raise FileNotFoundError(
            f"NIR band not found:\n{NIR_FILE}"
        )


def read_band(path):

    with rasterio.open(path) as src:

        dn = src.read(1).astype(np.float32)

        profile = src.profile.copy()
        transform = src.transform
        scale = src.scales[0]
        offset = src.offsets[0]
        nodata = src.nodata
        crs = src.crs

        valid = src.dataset_mask() > 0

        if nodata is not None:
            valid &= dn != nodata

    # Convert digital numbers to BOA reflectance.
    reflectance = dn * scale + offset

    return reflectance, valid, profile, transform, crs


def denoise_band(image, valid_mask):

    # OpenCV cannot process NaN values.
    # Invalid pixels are temporarily set to zero.
    image_for_filter = image.copy()
    image_for_filter[~valid_mask] = 0.0

    filtered = cv2.bilateralFilter(
        image_for_filter.astype(np.float32),
        d=0,
        sigmaColor=SIGMA_COLOR,
        sigmaSpace=SIGMA_SPACE
    )

    return filtered


def calculate_ndwi(green, nir, valid_mask):

    denominator = green + nir

    valid = valid_mask & (
        np.abs(denominator) > 1e-8
    )

    ndwi = np.full(
        green.shape,
        OUTPUT_NODATA,
        dtype=np.float32
    )

    ndwi[valid] = (
        (green[valid] - nir[valid])
        / denominator[valid]
    )

    return ndwi, valid


def save_ndwi(path, ndwi, profile, transform):

    output_profile = profile.copy()

    output_profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=OUTPUT_NODATA,
        transform=transform,
        compress="deflate",
        predictor=3
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with rasterio.open(
        path,
        "w",
        **output_profile
    ) as dst:

        dst.write(ndwi, 1)

        dst.set_band_description(
            1,
            "NDWI"
        )

        dst.update_tags(
            formula="(Green - NIR) / (Green + NIR)",
            radiometric_conversion="DN * 0.0001 - 0.1",
            processing="Bilateral denoising"
        )


def print_statistics(name, ndwi, valid):

    values = ndwi[valid]

    print("\n" + "-" * 55)
    print(name)
    print("-" * 55)

    print(f"Valid pixels: {values.size}")
    print(f"Minimum NDWI: {np.min(values):.5f}")
    print(f"Maximum NDWI: {np.max(values):.5f}")
    print(f"Mean NDWI:    {np.mean(values):.5f}")
    print(f"Std NDWI:     {np.std(values):.5f}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SENTINEL-2 L2A COLLECTION 1 - NDWI")
    print("=" * 60)

    check_files()

    # --------------------------------------------------------
    # 1. Read Green and NIR
    # --------------------------------------------------------

    print("\nReading Green band...")
    green, valid_green, profile, transform, crs = read_band(
        GREEN_FILE
    )

    print("Reading NIR band...")
    nir, valid_nir, _, nir_transform, nir_crs = read_band(
        NIR_FILE
    )

    # --------------------------------------------------------
    # 2. Check alignment
    # --------------------------------------------------------

    if green.shape != nir.shape:
        raise ValueError(
            "Green and NIR have different dimensions."
        )

    if transform != nir_transform:
        raise ValueError(
            "Green and NIR have different transforms."
        )

    if crs != nir_crs:
        raise ValueError(
            "Green and NIR have different CRS."
        )

    # Common valid pixel mask
    valid = valid_green & valid_nir

    print(f"\nCommon valid pixels: {np.count_nonzero(valid)}")

    # --------------------------------------------------------
    # 3. Convert to BOA reflectance
    # --------------------------------------------------------

    print("\nConverting DN to BOA reflectance...")

    print("Formula: reflectance = DN * 0.0001 - 0.1")

    # --------------------------------------------------------
    # 4. Bilateral denoising
    # --------------------------------------------------------

    print("\nApplying bilateral denoising to Green...")
    green_filtered = denoise_band(green, valid)

    print("Applying bilateral denoising to NIR...")
    nir_filtered = denoise_band(nir, valid)

    # --------------------------------------------------------
    # 5. Calculate NDWI
    # --------------------------------------------------------

    print("\nCalculating NDWI...")

    ndwi, valid_ndwi = calculate_ndwi(
        green_filtered,
        nir_filtered,
        valid
    )

    # --------------------------------------------------------
    # 6. Scenario A: original geometry
    # --------------------------------------------------------

    output_a = OUTPUT_A / "NDWI.tif"

    save_ndwi(
        output_a,
        ndwi,
        profile,
        transform
    )

    print_statistics(
        "SCENARIO A - L2A ORIGINAL",
        ndwi,
        valid_ndwi
    )

    print(f"\nSaved: {output_a}")

    # --------------------------------------------------------
    # 7. Scenario B: geometrically corrected
    # --------------------------------------------------------

    # Shift the georeferencing without changing pixel values.
    corrected_transform = (
        transform
        * Affine.translation(
            SHIFT_X / transform.a,
            SHIFT_Y / transform.e
        )
    )

    output_b = OUTPUT_B / "NDWI.tif"

    save_ndwi(
        output_b,
        ndwi,
        profile,
        corrected_transform
    )

    print_statistics(
        "SCENARIO B - L2A GEOMETRICALLY CORRECTED",
        ndwi,
        valid_ndwi
    )

    print(f"\nSaved: {output_b}")

    # --------------------------------------------------------
    # 8. Final information
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("NDWI CALCULATION COMPLETED")
    print("=" * 60)

    print("\nScenario A:")
    print(output_a)

    print("\nScenario B:")
    print(output_b)

    print("\nGeometric correction:")
    print(f"  X shift: {SHIFT_X:.3f} m")
    print(f"  Y shift: {SHIFT_Y:.3f} m")

    print("\nThe two scenarios have the same NDWI pixel values.")
    print("Only their geographic positioning is different.")


if __name__ == "__main__":
    main()

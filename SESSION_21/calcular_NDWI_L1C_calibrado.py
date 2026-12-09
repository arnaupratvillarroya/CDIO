
from pathlib import Path

import cv2
import numpy as np
import rasterio


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SCENARIOS = {
    "C_L1C_radiometric": {
        "directory": (
            BASE_DIR
            / "Results"
            / "C_L1C_radiometric"
        ),
        "green": "B03_reflectance.tif",
        "nir": "B08_reflectance.tif"
    },

    "D_L1C_radiometric_geometric": {
        "directory": (
            BASE_DIR
            / "Results"
            / "D_L1C_radiometric_geometric"
        ),
        "green": "B03_reflectance_geometric.tif",
        "nir": "B08_reflectance_geometric.tif"
    }
}


# ============================================================
# PARAMETERS
# ============================================================

SIGMA_COLOR = 0.1
SIGMA_SPACE = 2

OUTPUT_NODATA = -9999.0

DENOMINATOR_EPSILON = 1e-8


# ============================================================
# READ REFLECTANCE RASTER
# ============================================================

def read_reflectance(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Raster not found:\n{path}"
        )

    with rasterio.open(path) as src:

        reflectance = src.read(1).astype(np.float32)

        valid = src.dataset_mask() > 0

        if src.nodata is not None:
            valid &= reflectance != src.nodata

        valid &= np.isfinite(reflectance)

        metadata = {
            "profile": src.profile.copy(),
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height
        }

    return reflectance, valid, metadata


# ============================================================
# BILATERAL DENOISING
# ============================================================

def denoise_band(image, valid):

    image_filter = image.copy()

    # Temporarily replace invalid pixels for OpenCV
    image_filter[~valid] = 0.0

    filtered = cv2.bilateralFilter(
        image_filter.astype(np.float32),
        d=0,
        sigmaColor=SIGMA_COLOR,
        sigmaSpace=SIGMA_SPACE
    )

    return filtered


# ============================================================
# CALCULATE NDWI
# ============================================================

def calculate_ndwi(green, nir, valid):

    denominator = green + nir

    valid_ndwi = (
        valid
        & np.isfinite(denominator)
        & (
            np.abs(denominator)
            > DENOMINATOR_EPSILON
        )
    )

    ndwi = np.full(
        green.shape,
        OUTPUT_NODATA,
        dtype=np.float32
    )

    ndwi[valid_ndwi] = (
        (green[valid_ndwi] - nir[valid_ndwi])
        / denominator[valid_ndwi]
    )

    return ndwi, valid_ndwi, denominator


# ============================================================
# SAVE NDWI
# ============================================================

def save_ndwi(path, ndwi, profile):

    output_profile = profile.copy()

    output_profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=OUTPUT_NODATA,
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
            "NDWI from radiometrically calibrated L1C"
        )

        dst.update_tags(
            formula="(Green - NIR) / (Green + NIR)",
            radiometric_method="Empirical two-point L1C-to-L2A transfer",
            denoising="Bilateral filter",
            sigma_color=str(SIGMA_COLOR),
            sigma_space=str(SIGMA_SPACE)
        )


# ============================================================
# PRINT DIAGNOSTICS
# ============================================================

def print_diagnostics(
    name,
    green,
    nir,
    denominator,
    ndwi,
    valid
):

    total = np.count_nonzero(valid)

    green_negative = np.count_nonzero(
        green[valid] < 0
    )

    nir_negative = np.count_nonzero(
        nir[valid] < 0
    )

    ndwi_values = ndwi[valid]

    above_one = np.count_nonzero(
        ndwi_values > 1
    )

    below_minus_one = np.count_nonzero(
        ndwi_values < -1
    )

    denominator_nonpositive = np.count_nonzero(
        denominator[valid] <= 0
    )

    near_zero = np.count_nonzero(
        np.abs(denominator[valid])
        < 0.01
    )

    water_pixels = np.count_nonzero(
        ndwi_values > 0
    )

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print(f"Valid pixels: {total}")

    print(
        f"Negative Green reflectance: "
        f"{green_negative} "
        f"({100 * green_negative / total:.3f}%)"
    )

    print(
        f"Negative NIR reflectance: "
        f"{nir_negative} "
        f"({100 * nir_negative / total:.3f}%)"
    )

    print(
        f"NDWI > 1: {above_one} "
        f"({100 * above_one / total:.3f}%)"
    )

    print(
        f"NDWI < -1: {below_minus_one} "
        f"({100 * below_minus_one / total:.3f}%)"
    )

    print(
        f"Denominator <= 0: {denominator_nonpositive}"
    )

    print(
        f"|Green + NIR| < 0.01: {near_zero}"
    )

    print(
        f"Water pixels (NDWI > 0): {water_pixels}"
    )

    print(
        f"Water percentage: "
        f"{100 * water_pixels / total:.2f}%"
    )

    print("\nNDWI statistics:")

    print(f"  Minimum: {np.min(ndwi_values):.6f}")
    print(f"  Maximum: {np.max(ndwi_values):.6f}")
    print(f"  Mean:    {np.mean(ndwi_values):.6f}")
    print(f"  Median:  {np.median(ndwi_values):.6f}")
    print(f"  Std:     {np.std(ndwi_values):.6f}")


# ============================================================
# PROCESS ONE SCENARIO
# ============================================================

def process_scenario(name, config):

    directory = config["directory"]

    green_path = directory / config["green"]
    nir_path = directory / config["nir"]

    print("\nReading Green...")
    green, valid_green, meta_green = read_reflectance(
        green_path
    )

    print("Reading NIR...")
    nir, valid_nir, meta_nir = read_reflectance(
        nir_path
    )

    # Check spatial alignment
    if green.shape != nir.shape:
        raise ValueError(
            f"Green and NIR dimensions differ in {name}."
        )

    if meta_green["transform"] != meta_nir["transform"]:
        raise ValueError(
            f"Green and NIR transforms differ in {name}."
        )

    if meta_green["crs"] != meta_nir["crs"]:
        raise ValueError(
            f"Green and NIR CRS differ in {name}."
        )

    valid = valid_green & valid_nir

    print(f"Common valid pixels: {np.count_nonzero(valid)}")

    # Bilateral denoising
    print("Applying bilateral filter to Green...")
    green_filtered = denoise_band(
        green,
        valid
    )

    print("Applying bilateral filter to NIR...")
    nir_filtered = denoise_band(
        nir,
        valid
    )

    # NDWI
    print("Calculating NDWI...")

    ndwi, valid_ndwi, denominator = calculate_ndwi(
        green_filtered,
        nir_filtered,
        valid
    )

    # Save output
    output_path = directory / "NDWI.tif"

    save_ndwi(
        output_path,
        ndwi,
        meta_green["profile"]
    )

    print_diagnostics(
        name,
        green_filtered,
        nir_filtered,
        denominator,
        ndwi,
        valid_ndwi
    )

    print(f"\nNDWI saved:\n{output_path}")

    return {
        "ndwi": ndwi,
        "valid": valid_ndwi,
        "transform": meta_green["transform"],
        "crs": meta_green["crs"]
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("NDWI - L1C RADIOMETRICALLY CALIBRATED")
    print("=" * 65)

    results = {}

    for name, config in SCENARIOS.items():

        results[name] = process_scenario(
            name,
            config
        )

    # --------------------------------------------------------
    # Compare C and D
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("COMPARISON C VS D")
    print("=" * 65)

    c = results["C_L1C_radiometric"]
    d = results["D_L1C_radiometric_geometric"]

    common = c["valid"] & d["valid"]

    same_values = np.allclose(
        c["ndwi"][common],
        d["ndwi"][common],
        rtol=0,
        atol=0
    )

    print(
        "Same NDWI pixel values:",
        same_values
    )

    print(
        "Same dimensions:",
        c["ndwi"].shape == d["ndwi"].shape
    )

    print(
        "Same CRS:",
        c["crs"] == d["crs"]
    )

    print("\nC and D should have identical pixel values.")
    print("Only the geographic positioning changes.")

    print("\n" + "=" * 65)
    print("NDWI CALCULATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()

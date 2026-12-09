
from pathlib import Path
import csv

import numpy as np
import rasterio
from affine import Affine


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CONFIG_FILE = (
    BASE_DIR / "radiometric_calibration_config.csv"
)

RESULTS_DIR = BASE_DIR / "Results"

OUTPUT_C = RESULTS_DIR / "C_L1C_radiometric"
OUTPUT_D = RESULTS_DIR / "D_L1C_radiometric_geometric"

COEFFICIENTS_FILE = (
    RESULTS_DIR
    / "radiometric_calibration"
    / "calibration_coefficients.csv"
)


# ============================================================
# L1C RADIOMETRIC PARAMETERS
# ============================================================

QUANTIFICATION_VALUE = 10000.0
RADIO_ADD_OFFSET = -1000.0

# Geometric correction already obtained previously
SHIFT_X = -7.032
SHIFT_Y = 3.897

OUTPUT_NODATA = -9999.0

BANDS = ["B02", "B03", "B04", "B08"]


# ============================================================
# READ CALIBRATION CONFIGURATION
# ============================================================

def read_config():

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Configuration file not found:\n{CONFIG_FILE}"
        )

    rows = {}

    with open(
        CONFIG_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            band = row["band"].strip()

            if band not in BANDS:
                continue

            rows[band] = row

    missing = [
        band for band in BANDS
        if band not in rows
    ]

    if missing:
        raise ValueError(
            f"Missing calibration bands: {missing}"
        )

    return rows


# ============================================================
# CALCULATE TWO-POINT CALIBRATION
# ============================================================

def calculate_coefficients(row, band):

    dn_dark = float(row["dn_dark"])
    dn_bright = float(row["dn_bright"])

    rho_dark = float(row["rho_dark"])
    rho_bright = float(row["rho_bright"])

    if np.isclose(dn_dark, dn_bright):
        raise ValueError(
            f"Dark and bright DN are equal in {band}."
        )

    # Convert the two L1C reference DN values to TOA reflectance
    toa_dark = (
        dn_dark + RADIO_ADD_OFFSET
    ) / QUANTIFICATION_VALUE

    toa_bright = (
        dn_bright + RADIO_ADD_OFFSET
    ) / QUANTIFICATION_VALUE

    if np.isclose(toa_dark, toa_bright):
        raise ValueError(
            f"TOA reference values are equal in {band}."
        )

    # Linear relationship:
    # rho_BOA = slope * rho_TOA + intercept

    slope = (
        rho_bright - rho_dark
    ) / (
        toa_bright - toa_dark
    )

    intercept = (
        rho_dark - slope * toa_dark
    )

    return {
        "band": band,
        "dn_dark": dn_dark,
        "dn_bright": dn_bright,
        "toa_dark": toa_dark,
        "toa_bright": toa_bright,
        "rho_dark": rho_dark,
        "rho_bright": rho_bright,
        "slope": slope,
        "intercept": intercept
    }


# ============================================================
# CALIBRATE ONE RASTER
# ============================================================

def calibrate_raster(input_path, output_path, coefficients):

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input raster not found:\n{input_path}"
        )

    with rasterio.open(input_path) as src:

        dn = src.read(1).astype(np.float32)

        valid = src.dataset_mask() > 0

        if src.nodata is not None:
            valid &= dn != src.nodata

        valid &= np.isfinite(dn)

        if not np.any(valid):
            raise ValueError(
                f"No valid pixels in {input_path.name}"
            )

        # L1C DN -> TOA reflectance
        toa = (
            dn[valid] + RADIO_ADD_OFFSET
        ) / QUANTIFICATION_VALUE

        # TOA -> BOA using the two-point transfer
        rho = (
            coefficients["slope"] * toa
            + coefficients["intercept"]
        )

        output = np.full(
            dn.shape,
            OUTPUT_NODATA,
            dtype=np.float32
        )

        output[valid] = rho.astype(np.float32)

        profile = src.profile.copy()
        original_transform = src.transform

    # Store calibrated BOA reflectance
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=OUTPUT_NODATA,
        compress="deflate",
        predictor=3
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with rasterio.open(
        output_path,
        "w",
        **profile
    ) as dst:

        dst.write(output, 1)

        dst.set_band_description(
            1,
            "Empirically calibrated BOA reflectance"
        )

        dst.update_tags(
            calibration_method="Two-point linear L1C-to-L2A transfer",
            formula="rho_BOA = slope * rho_TOA + intercept",
            slope=str(coefficients["slope"]),
            intercept=str(coefficients["intercept"]),
            dark_reference_rho=str(coefficients["rho_dark"]),
            bright_reference_rho=str(coefficients["rho_bright"]),
            source="Sentinel-2 L1C and paired L2A Collection 1",
            campaign_date="2026-11-27"
        )

    # Statistics without NoData
    minimum = float(np.min(rho))
    maximum = float(np.max(rho))
    mean = float(np.mean(rho))

    negative = int(np.count_nonzero(rho < 0))
    above_one = int(np.count_nonzero(rho > 1))

    return {
        "transform": original_transform,
        "valid_pixels": int(np.count_nonzero(valid)),
        "minimum": minimum,
        "maximum": maximum,
        "mean": mean,
        "negative_pixels": negative,
        "above_one_pixels": above_one
    }


# ============================================================
# CREATE GEOMETRICALLY CORRECTED VERSION
# ============================================================

def create_geometric_version(
    source_path,
    output_path,
    shift_x,
    shift_y
):

    with rasterio.open(source_path) as src:

        data = src.read(1)
        profile = src.profile.copy()
        original_transform = src.transform

    # Translate the geographic origin without changing
    # the values or the grid dimensions.
    corrected_transform = (
        original_transform
        * Affine.translation(
            shift_x / original_transform.a,
            shift_y / original_transform.e
        )
    )

    profile.update(
        transform=corrected_transform,
        compress="deflate"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with rasterio.open(
        output_path,
        "w",
        **profile
    ) as dst:

        dst.write(data, 1)

        dst.set_band_description(
            1,
            "Empirically calibrated BOA reflectance, geometric correction"
        )

        dst.update_tags(
            geometric_shift_x_m=str(shift_x),
            geometric_shift_y_m=str(shift_y),
            radiometric_method="Two-point linear L1C-to-L2A transfer"
        )


# ============================================================
# SAVE COEFFICIENTS
# ============================================================

def save_coefficients(coefficients_list):

    COEFFICIENTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "band",
        "dn_dark",
        "dn_bright",
        "toa_dark",
        "toa_bright",
        "rho_dark",
        "rho_bright",
        "slope",
        "intercept"
    ]

    with open(
        COEFFICIENTS_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(coefficients_list)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("SENTINEL-2 L1C RADIOMETRIC CALIBRATION")
    print("=" * 65)

    config = read_config()

    coefficients_list = []

    for band in BANDS:

        print("\n" + "-" * 65)
        print(f"CALIBRATING {band}")
        print("-" * 65)

        row = config[band]

        coefficients = calculate_coefficients(
            row,
            band
        )

        coefficients_list.append(coefficients)

        print(
            f"Dark L1C TOA:   {coefficients['toa_dark']:.6f}"
        )
        print(
            f"Bright L1C TOA: {coefficients['toa_bright']:.6f}"
        )

        print(
            f"Dark L2A BOA:   {coefficients['rho_dark']:.6f}"
        )
        print(
            f"Bright L2A BOA: {coefficients['rho_bright']:.6f}"
        )

        print(
            f"Slope:          {coefficients['slope']:.10f}"
        )
        print(
            f"Intercept:      {coefficients['intercept']:.10f}"
        )

        input_path = (
            BASE_DIR / Path(row["input_tif"])
        ).resolve()

        output_c = (
            BASE_DIR / Path(row["output_tif"])
        ).resolve()

        output_d = (
            OUTPUT_D
            / f"{band}_reflectance_geometric.tif"
        )

        print("\nCreating radiometrically calibrated raster...")

        stats = calibrate_raster(
            input_path,
            output_c,
            coefficients
        )

        print(f"Saved C: {output_c}")
        print(f"Valid pixels: {stats['valid_pixels']}")
        print(f"Minimum: {stats['minimum']:.6f}")
        print(f"Maximum: {stats['maximum']:.6f}")
        print(f"Mean: {stats['mean']:.6f}")
        print(f"Negative pixels: {stats['negative_pixels']}")
        print(f"Pixels above 1: {stats['above_one_pixels']}")

        print("\nCreating geometrically corrected version...")

        create_geometric_version(
            output_c,
            output_d,
            SHIFT_X,
            SHIFT_Y
        )

        print(f"Saved D: {output_d}")

    save_coefficients(
        coefficients_list
    )

    print("\n" + "=" * 65)
    print("RADIOMETRIC CALIBRATION COMPLETED")
    print("=" * 65)

    print("\nScenario C:")
    print(OUTPUT_C)

    print("\nScenario D:")
    print(OUTPUT_D)

    print("\nCalibration coefficients:")
    print(COEFFICIENTS_FILE)

    print("\nNo reflectance values have been clipped.")
    print("Negative or above-one values are reported for inspection.")


if __name__ == "__main__":
    main()

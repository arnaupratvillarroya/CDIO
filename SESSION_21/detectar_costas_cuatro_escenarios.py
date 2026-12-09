
from pathlib import Path
import csv

import numpy as np
import rasterio


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "Results"

SCENARIOS = {
    "A_L2A_original": RESULTS_DIR / "A_L2A_original",
    "B_L2A_geometric": RESULTS_DIR / "B_L2A_geometric",
    "C_L1C_radiometric": RESULTS_DIR / "C_L1C_radiometric",
    "D_L1C_radiometric_geometric": (
        RESULTS_DIR / "D_L1C_radiometric_geometric"
    )
}

SUMMARY_FILE = RESULTS_DIR / "coastline_comparison.csv"

NDWI_FILENAME = "NDWI.tif"
WATER_FILENAME = "Waterbody.tif"
COASTLINE_FILENAME = "Coastline.tif"

NDWI_THRESHOLD = 0.0
OUTPUT_NODATA = 255

# Four-neighbour connectivity
NEIGHBOURS = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1)
]


# ============================================================
# READ NDWI
# ============================================================

def read_ndwi(path):

    if not path.exists():
        raise FileNotFoundError(
            f"NDWI file not found:\n{path}"
        )

    with rasterio.open(path) as src:

        ndwi = src.read(1).astype(np.float32)

        valid = src.dataset_mask() > 0

        if src.nodata is not None:
            valid &= ndwi != src.nodata

        valid &= np.isfinite(ndwi)

        metadata = {
            "profile": src.profile.copy(),
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height
        }

    return ndwi, valid, metadata


# ============================================================
# CLASSIFY WATER AND LAND
# ============================================================

def classify_water(ndwi, valid):

    water = np.zeros(
        ndwi.shape,
        dtype=bool
    )

    water[valid] = (
        ndwi[valid] > NDWI_THRESHOLD
    )

    land = valid & ~water

    return water, land


# ============================================================
# DETECT COASTLINE
# ============================================================

def detect_coastline(water, land):

    height, width = water.shape

    coastline = np.zeros(
        (height, width),
        dtype=bool
    )

    # A coastline pixel is a water pixel with at least
    # one valid land pixel among its four neighbours.

    for dr, dc in NEIGHBOURS:

        row_start = max(0, -dr)
        row_end = min(height, height - dr)

        col_start = max(0, -dc)
        col_end = min(width, width - dc)

        neighbour_land = land[
            row_start + dr:row_end + dr,
            col_start + dc:col_end + dc
        ]

        current_water = water[
            row_start:row_end,
            col_start:col_end
        ]

        coastline[
            row_start:row_end,
            col_start:col_end
        ] |= (
            current_water & neighbour_land
        )

    return coastline


# ============================================================
# SAVE MASK
# ============================================================

def save_mask(path, mask, valid, profile, description):

    output = np.full(
        mask.shape,
        OUTPUT_NODATA,
        dtype=np.uint8
    )

    output[valid] = mask[valid].astype(np.uint8)

    output_profile = profile.copy()

    output_profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=OUTPUT_NODATA,
        compress="deflate"
    )

    with rasterio.open(
        path,
        "w",
        **output_profile
    ) as dst:

        dst.write(output, 1)

        dst.set_band_description(
            1,
            description
        )

        dst.update_tags(
            ndwi_threshold=str(NDWI_THRESHOLD),
            coastline_connectivity="4 neighbours"
        )


# ============================================================
# PROCESS ONE SCENARIO
# ============================================================

def process_scenario(name, directory):

    print("\n" + "=" * 65)
    print(f"SCENARIO: {name}")
    print("=" * 65)

    ndwi_path = directory / NDWI_FILENAME

    ndwi, valid, metadata = read_ndwi(
        ndwi_path
    )

    water, land = classify_water(
        ndwi,
        valid
    )

    coastline = detect_coastline(
        water,
        land
    )

    water_path = directory / WATER_FILENAME
    coastline_path = directory / COASTLINE_FILENAME

    save_mask(
        water_path,
        water,
        valid,
        metadata["profile"],
        "Waterbody mask: 1=water, 0=land"
    )

    save_mask(
        coastline_path,
        coastline,
        valid,
        metadata["profile"],
        "Coastline: water pixels adjacent to land"
    )

    valid_count = int(np.count_nonzero(valid))
    water_count = int(np.count_nonzero(water))
    land_count = int(np.count_nonzero(land))
    coastline_count = int(np.count_nonzero(coastline))

    water_percentage = (
        100 * water_count / valid_count
        if valid_count else 0
    )

    values = ndwi[valid]

    above_one = int(
        np.count_nonzero(values > 1)
    )

    below_minus_one = int(
        np.count_nonzero(values < -1)
    )

    print(f"CRS: {metadata['crs']}")
    print(f"Transform:\n{metadata['transform']}")

    print(f"\nValid pixels: {valid_count}")
    print(f"Water pixels: {water_count}")
    print(f"Land pixels: {land_count}")
    print(f"Coastline pixels: {coastline_count}")
    print(f"Water percentage: {water_percentage:.2f}%")

    print(f"NDWI > 1: {above_one}")
    print(f"NDWI < -1: {below_minus_one}")

    print(f"\nWater mask saved:\n{water_path}")
    print(f"Coastline saved:\n{coastline_path}")

    return {
        "ndwi": ndwi,
        "valid": valid,
        "water": water,
        "coastline": coastline,
        "transform": metadata["transform"],
        "crs": metadata["crs"],
        "valid_pixels": valid_count,
        "water_pixels": water_count,
        "land_pixels": land_count,
        "coastline_pixels": coastline_count,
        "water_percentage": water_percentage,
        "ndwi_above_one": above_one,
        "ndwi_below_minus_one": below_minus_one
    }


# ============================================================
# COMPARISON METRICS
# ============================================================

def calculate_iou(mask_a, mask_b, valid):

    a = mask_a[valid]
    b = mask_b[valid]

    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)

    if union == 0:
        return 1.0

    return intersection / union


def compare_pair(name_a, name_b, results):

    a = results[name_a]
    b = results[name_b]

    common = a["valid"] & b["valid"]

    if not np.any(common):
        raise ValueError(
            f"No common valid pixels for {name_a} and {name_b}."
        )

    water_a = a["water"]
    water_b = b["water"]

    coast_a = a["coastline"]
    coast_b = b["coastline"]

    water_agreement = np.mean(
        water_a[common] == water_b[common]
    )

    coastline_agreement = np.mean(
        coast_a[common] == coast_b[common]
    )

    water_iou = calculate_iou(
        water_a,
        water_b,
        common
    )

    coastline_iou = calculate_iou(
        coast_a,
        coast_b,
        common
    )

    water_differences = np.count_nonzero(
        water_a[common] != water_b[common]
    )

    coastline_differences = np.count_nonzero(
        coast_a[common] != coast_b[common]
    )

    return {
        "scenario_1": name_a,
        "scenario_2": name_b,
        "common_valid_pixels": int(np.count_nonzero(common)),
        "water_agreement_percent": 100 * water_agreement,
        "water_iou": water_iou,
        "water_different_pixels": int(water_differences),
        "coastline_agreement_percent": 100 * coastline_agreement,
        "coastline_iou": coastline_iou,
        "coastline_different_pixels": int(coastline_differences)
    }


# ============================================================
# SAVE SUMMARY
# ============================================================

def save_summary(results, comparisons):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_rows = []

    for name, result in results.items():

        summary_rows.append({
            "scenario": name,
            "valid_pixels": result["valid_pixels"],
            "water_pixels": result["water_pixels"],
            "land_pixels": result["land_pixels"],
            "coastline_pixels": result["coastline_pixels"],
            "water_percentage": result["water_percentage"],
            "ndwi_above_one": result["ndwi_above_one"],
            "ndwi_below_minus_one": result["ndwi_below_minus_one"]
        })

    comparison_path = (
        RESULTS_DIR / "scenario_comparison.csv"
    )

    with open(
        comparison_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    with open(
        SUMMARY_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(comparisons[0].keys())
        )

        writer.writeheader()
        writer.writerows(comparisons)

    print("\nSummary saved:")
    print(comparison_path)

    print("\nPairwise comparisons saved:")
    print(SUMMARY_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("COASTLINE DETECTION - FOUR SCENARIOS")
    print("=" * 65)

    results = {}

    for name, directory in SCENARIOS.items():

        results[name] = process_scenario(
            name,
            directory
        )

    # --------------------------------------------------------
    # Compare scenarios
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PAIRWISE COMPARISONS")
    print("=" * 65)

    pairs = [
        ("A_L2A_original", "B_L2A_geometric"),
        ("C_L1C_radiometric", "D_L1C_radiometric_geometric"),
        ("A_L2A_original", "C_L1C_radiometric"),
        ("B_L2A_geometric", "D_L1C_radiometric_geometric")
    ]

    comparisons = []

    for name_a, name_b in pairs:

        comparison = compare_pair(
            name_a,
            name_b,
            results
        )

        comparisons.append(comparison)

        print(f"\n{name_a} VS {name_b}")

        print(
            "Water agreement: "
            f"{comparison['water_agreement_percent']:.3f}%"
        )

        print(
            "Water IoU: "
            f"{comparison['water_iou']:.5f}"
        )

        print(
            "Different water pixels: "
            f"{comparison['water_different_pixels']}"
        )

        print(
            "Coastline agreement: "
            f"{comparison['coastline_agreement_percent']:.3f}%"
        )

        print(
            "Coastline IoU: "
            f"{comparison['coastline_iou']:.5f}"
        )

        print(
            "Different coastline pixels: "
            f"{comparison['coastline_different_pixels']}"
        )

    save_summary(
        results,
        comparisons
    )

    print("\n" + "=" * 65)
    print("ALL FOUR COASTLINES GENERATED")
    print("=" * 65)


if __name__ == "__main__":
    main()

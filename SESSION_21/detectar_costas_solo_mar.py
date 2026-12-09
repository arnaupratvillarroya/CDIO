
from pathlib import Path
import csv

import cv2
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

SUMMARY_FILE = RESULTS_DIR / "coastal_ocean_summary.csv"

OUTPUT_WATER = "Waterbody_ocean.tif"
OUTPUT_COAST = "Coastline_ocean.tif"

NDWI_THRESHOLD = 0.0
OUTPUT_NODATA = 255

# Four-neighbour coastline detection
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
            f"NDWI not found:\n{path}"
        )

    with rasterio.open(path) as src:

        ndwi = src.read(1).astype(np.float32)

        valid = src.dataset_mask() > 0

        if src.nodata is not None:
            valid &= ndwi != src.nodata

        valid &= np.isfinite(ndwi)

        profile = src.profile.copy()

    return ndwi, valid, profile


# ============================================================
# CONNECTED COMPONENTS
# ============================================================

def retain_ocean_component(water):

    height, width = water.shape

    if height < 1:
        raise ValueError("Empty water mask.")

    # Label connected water regions using 8-connectivity.
    number_labels, labels = cv2.connectedComponents(
        water.astype(np.uint8),
        connectivity=8
    )

    # First try components touching the last image row.
    selected_labels = np.unique(labels[-1, :])
    selected_labels = selected_labels[
        selected_labels != 0
    ]

    # Fallback if no water touches the last row:
    # search progressively in the last few rows.
    if selected_labels.size == 0:

        for depth in [2, 3, 5]:

            bottom_labels = np.unique(
                labels[max(0, height - depth):, :]
            )

            bottom_labels = bottom_labels[
                bottom_labels != 0
            ]

            if bottom_labels.size > 0:

                selected_labels = bottom_labels

                print(
                    "WARNING: no water component directly "
                    "touches the bottom edge."
                )

                print(
                    f"Using the last {depth} rows "
                    "to identify the sea."
                )

                break

    if selected_labels.size == 0:
        raise RuntimeError(
            "No water component reaches the bottom "
            "of the image. Cannot identify the sea automatically."
        )

    ocean = np.isin(
        labels,
        selected_labels
    ) & water

    total_water = int(np.count_nonzero(water))
    ocean_pixels = int(np.count_nonzero(ocean))

    removed_pixels = total_water - ocean_pixels

    return ocean, {
        "components_total": number_labels - 1,
        "components_selected": int(selected_labels.size),
        "raw_water_pixels": total_water,
        "ocean_pixels": ocean_pixels,
        "removed_inland_pixels": removed_pixels
    }


# ============================================================
# DETECT COASTLINE
# ============================================================

def detect_coastline(ocean, valid):

    height, width = ocean.shape

    # Valid pixels not classified as sea are treated as land
    # for the purpose of detecting the outer sea boundary.
    land = valid & ~ocean

    coastline = np.zeros(
        (height, width),
        dtype=bool
    )

    for dr, dc in NEIGHBOURS:

        row_start = max(0, -dr)
        row_end = min(height, height - dr)

        col_start = max(0, -dc)
        col_end = min(width, width - dc)

        neighbour_land = land[
            row_start + dr:row_end + dr,
            col_start + dc:col_end + dc
        ]

        current_ocean = ocean[
            row_start:row_end,
            col_start:col_end
        ]

        coastline[
            row_start:row_end,
            col_start:col_end
        ] |= (
            current_ocean & neighbour_land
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
            component_connectivity="8 neighbours",
            coastline_connectivity="4 neighbours",
            method="Water components connected to bottom image edge"
        )


# ============================================================
# PROCESS ONE SCENARIO
# ============================================================

def process_scenario(name, directory):

    print("\n" + "=" * 65)
    print(f"SCENARIO: {name}")
    print("=" * 65)

    ndwi, valid, profile = read_ndwi(
        directory / "NDWI.tif"
    )

    water = (
        (ndwi > NDWI_THRESHOLD)
        & valid
    )

    ocean, component_stats = retain_ocean_component(
        water
    )

    coastline = detect_coastline(
        ocean,
        valid
    )

    # Save the ocean mask and its coastline.
    water_path = directory / OUTPUT_WATER
    coast_path = directory / OUTPUT_COAST

    save_mask(
        water_path,
        ocean,
        valid,
        profile,
        "Ocean mask: 1=sea, 0=other valid pixels"
    )

    save_mask(
        coast_path,
        coastline,
        valid,
        profile,
        "Sea coastline: ocean pixels adjacent to non-ocean"
    )

    valid_pixels = int(np.count_nonzero(valid))
    land_pixels = valid_pixels - component_stats["ocean_pixels"]
    coastline_pixels = int(np.count_nonzero(coastline))

    water_percentage = (
        100 * component_stats["ocean_pixels"] / valid_pixels
        if valid_pixels else 0
    )

    print(
        f"Original water pixels: "
        f"{component_stats['raw_water_pixels']}"
    )

    print(
        f"Connected components: "
        f"{component_stats['components_total']}"
    )

    print(
        f"Ocean components retained: "
        f"{component_stats['components_selected']}"
    )

    print(
        f"Inland water pixels removed: "
        f"{component_stats['removed_inland_pixels']}"
    )

    print(f"Valid pixels: {valid_pixels}")
    print(f"Ocean pixels: {component_stats['ocean_pixels']}")
    print(f"Other valid pixels: {land_pixels}")
    print(f"Coastline pixels: {coastline_pixels}")
    print(f"Ocean percentage: {water_percentage:.2f}%")

    print(f"\nOcean mask saved:\n{water_path}")
    print(f"Coastline saved:\n{coast_path}")

    return {
        "scenario": name,
        "valid_pixels": valid_pixels,
        **component_stats,
        "land_pixels": land_pixels,
        "coastline_pixels": coastline_pixels,
        "ocean_percentage": water_percentage
    }


# ============================================================
# SAVE SUMMARY
# ============================================================

def save_summary(rows):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        SUMMARY_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nSummary saved:")
    print(SUMMARY_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("CASTELldEFELS - SEA-ONLY COASTLINE DETECTION")
    print("=" * 65)

    rows = []

    for name, directory in SCENARIOS.items():

        row = process_scenario(
            name,
            directory
        )

        rows.append(row)

    save_summary(rows)

    print("\n" + "=" * 65)
    print("SEA-ONLY COASTLINES COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()


from pathlib import Path

import numpy as np
import rasterio


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SCENARIOS = {
    "A_L2A_original": (
        BASE_DIR / "Results" / "A_L2A_original"
    ),
    "B_L2A_geometric": (
        BASE_DIR / "Results" / "B_L2A_geometric"
    )
}

NDWI_FILENAME = "NDWI.tif"

WATER_FILENAME = "Waterbody.tif"
COASTLINE_FILENAME = "Coastline.tif"


# ============================================================
# PARAMETERS
# ============================================================

NDWI_THRESHOLD = 0.0

# Four-neighbour connectivity:
# up, down, left and right.
NEIGHBOURS = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1)
]

OUTPUT_NODATA = 255


# ============================================================
# FUNCTIONS
# ============================================================

def read_ndwi(path):

    if not path.exists():
        raise FileNotFoundError(
            f"NDWI file not found:\n{path}"
        )

    with rasterio.open(path) as src:

        ndwi = src.read(1)

        valid = src.dataset_mask() > 0

        if src.nodata is not None:
            valid &= ndwi != src.nodata

        profile = src.profile.copy()

        transform = src.transform
        crs = src.crs

    return ndwi, valid, profile, transform, crs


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


def detect_coastline(water, land):

    height, width = water.shape

    coastline = np.zeros(
        (height, width),
        dtype=bool
    )

    # A water pixel is part of the coastline
    # when at least one valid neighbouring pixel is land.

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


def process_scenario(name, directory):

    print("\n" + "=" * 60)
    print(f"SCENARIO: {name}")
    print("=" * 60)

    ndwi_path = directory / NDWI_FILENAME

    ndwi, valid, profile, transform, crs = read_ndwi(
        ndwi_path
    )

    # --------------------------------------------------------
    # 1. Classify water and land
    # --------------------------------------------------------

    water, land = classify_water(
        ndwi,
        valid
    )

    # --------------------------------------------------------
    # 2. Detect coastline
    # --------------------------------------------------------

    coastline = detect_coastline(
        water,
        land
    )

    # --------------------------------------------------------
    # 3. Save water mask
    # --------------------------------------------------------

    water_path = directory / WATER_FILENAME

    save_mask(
        water_path,
        water,
        valid,
        profile,
        "Waterbody mask: 1=water, 0=land"
    )

    # --------------------------------------------------------
    # 4. Save coastline
    # --------------------------------------------------------

    coastline_path = directory / COASTLINE_FILENAME

    save_mask(
        coastline_path,
        coastline,
        valid,
        profile,
        "Coastline: water pixels adjacent to land"
    )

    # --------------------------------------------------------
    # 5. Statistics
    # --------------------------------------------------------

    valid_count = np.count_nonzero(valid)
    water_count = np.count_nonzero(water)
    land_count = np.count_nonzero(land)
    coastline_count = np.count_nonzero(coastline)

    water_percentage = (
        100 * water_count / valid_count
        if valid_count else 0
    )

    print(f"CRS: {crs}")
    print(f"Transform: {transform}")

    print(f"\nValid pixels: {valid_count}")
    print(f"Water pixels: {water_count}")
    print(f"Land pixels: {land_count}")
    print(f"Coastline pixels: {coastline_count}")

    print(
        f"Water percentage: {water_percentage:.2f}%"
    )

    print(f"\nWater mask saved:\n{water_path}")
    print(f"Coastline saved:\n{coastline_path}")

    return water, coastline, valid


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SENTINEL-2 L2A COLLECTION 1")
    print("WATERBODY AND COASTLINE DETECTION")
    print("=" * 60)

    results = {}

    for name, directory in SCENARIOS.items():

        results[name] = process_scenario(
            name,
            directory
        )

    # --------------------------------------------------------
    # Compare pixel classifications
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("COMPARISON A VS B")
    print("=" * 60)

    water_a, coast_a, valid_a = results[
        "A_L2A_original"
    ]

    water_b, coast_b, valid_b = results[
        "B_L2A_geometric"
    ]

    common_valid = valid_a & valid_b

    print(
        "Same water classification:",
        np.array_equal(
            water_a[common_valid],
            water_b[common_valid]
        )
    )

    print(
        "Same coastline pixels:",
        np.array_equal(
            coast_a[common_valid],
            coast_b[common_valid]
        )
    )

    print("\nThe pixel classifications should be identical.")
    print("Their geographic positions are different.")

    print("\n" + "=" * 60)
    print("PROCESS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()

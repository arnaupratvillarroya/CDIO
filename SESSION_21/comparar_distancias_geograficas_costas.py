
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

COMPARISONS = [
    ("A_L2A_original", "B_L2A_geometric"),
    ("C_L1C_radiometric", "D_L1C_radiometric_geometric"),
    ("A_L2A_original", "C_L1C_radiometric"),
    ("B_L2A_geometric", "D_L1C_radiometric_geometric")
]

OUTPUT_CSV = (
    RESULTS_DIR
    / "coastline_geospatial_distance_comparison.csv"
)


# ============================================================
# READ COASTLINE AND CONVERT PIXELS TO UTM COORDINATES
# ============================================================

def read_coastline_coordinates(directory):

    path = directory / "Coastline_ocean.tif"

    if not path.exists():
        raise FileNotFoundError(
            f"Coastline not found:\n{path}"
        )

    with rasterio.open(path) as src:

        data = src.read(1)

        valid = src.dataset_mask() > 0

        if src.nodata is not None:
            valid &= data != src.nodata

        coastline = (
            (data == 1)
            & valid
        )

        transform = src.transform
        crs = src.crs
        height = src.height
        width = src.width

    rows, cols = np.where(coastline)

    if rows.size == 0:
        raise ValueError(
            f"No coastline pixels in {path}"
        )

    # Centre coordinates of each coastline pixel.
    x = (
        transform.c
        + (cols + 0.5) * transform.a
        + (rows + 0.5) * transform.b
    )

    y = (
        transform.f
        + (cols + 0.5) * transform.d
        + (rows + 0.5) * transform.e
    )

    coordinates = np.column_stack(
        (x, y)
    )

    return {
        "coordinates": coordinates,
        "crs": crs,
        "transform": transform,
        "height": height,
        "width": width,
        "pixels": int(rows.size)
    }


# ============================================================
# NEAREST-NEIGHBOUR DISTANCES
# ============================================================

def nearest_distances(points_a, points_b):

    # Pairwise Euclidean distances in metres.
    difference = (
        points_a[:, np.newaxis, :]
        - points_b[np.newaxis, :, :]
    )

    distances = np.sqrt(
        np.sum(difference ** 2, axis=2)
    )

    nearest_a_to_b = np.min(
        distances,
        axis=1
    )

    nearest_b_to_a = np.min(
        distances,
        axis=0
    )

    return nearest_a_to_b, nearest_b_to_a


# ============================================================
# CALCULATE SYMMETRIC GEOGRAPHIC METRICS
# ============================================================

def compare_coastlines(name_a, name_b, coastlines):

    a = coastlines[name_a]
    b = coastlines[name_b]

    if a["crs"] != b["crs"]:
        raise ValueError(
            f"Different CRS: {name_a} and {name_b}"
        )

    if a["crs"].to_string() != "EPSG:32631":
        raise ValueError(
            f"Unexpected CRS: {a['crs']}"
        )

    points_a = a["coordinates"]
    points_b = b["coordinates"]

    distance_a_to_b, distance_b_to_a = (
        nearest_distances(
            points_a,
            points_b
        )
    )

    all_distances = np.concatenate(
        [
            distance_a_to_b,
            distance_b_to_a
        ]
    )

    mean_distance = float(
        np.mean(all_distances)
    )

    median_distance = float(
        np.median(all_distances)
    )

    p95_distance = float(
        np.percentile(all_distances, 95)
    )

    maximum_distance = float(
        np.max(all_distances)
    )

    hausdorff = max(
        float(np.max(distance_a_to_b)),
        float(np.max(distance_b_to_a))
    )

    percent_within_5m = (
        100
        * np.count_nonzero(all_distances <= 5)
        / all_distances.size
    )

    percent_within_10m = (
        100
        * np.count_nonzero(all_distances <= 10)
        / all_distances.size
    )

    percent_within_15m = (
        100
        * np.count_nonzero(all_distances <= 15)
        / all_distances.size
    )

    result = {
        "scenario_1": name_a,
        "scenario_2": name_b,
        "coastline_pixels_1": a["pixels"],
        "coastline_pixels_2": b["pixels"],
        "mean_distance_m": mean_distance,
        "median_distance_m": median_distance,
        "p95_distance_m": p95_distance,
        "maximum_nearest_distance_m": maximum_distance,
        "hausdorff_distance_m": hausdorff,
        "within_5m_percent": percent_within_5m,
        "within_10m_percent": percent_within_10m,
        "within_15m_percent": percent_within_15m
    }

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("GEOGRAPHIC COASTLINE DISTANCE COMPARISON")
    print("=" * 70)

    coastlines = {}

    # --------------------------------------------------------
    # Load the four coastlines
    # --------------------------------------------------------

    for name, directory in SCENARIOS.items():

        print(f"\nLoading {name}...")

        coastlines[name] = (
            read_coastline_coordinates(directory)
        )

        item = coastlines[name]

        print(f"CRS: {item['crs']}")
        print(f"Coastline pixels: {item['pixels']}")

        print(
            "Transform:\n",
            item["transform"]
        )

    # --------------------------------------------------------
    # Compare pairs
    # --------------------------------------------------------

    results = []

    for name_a, name_b in COMPARISONS:

        result = compare_coastlines(
            name_a,
            name_b,
            coastlines
        )

        results.append(result)

        print("\n" + "-" * 70)
        print(f"{name_a} VS {name_b}")
        print("-" * 70)

        print(
            f"Mean distance: "
            f"{result['mean_distance_m']:.3f} m"
        )

        print(
            f"Median distance: "
            f"{result['median_distance_m']:.3f} m"
        )

        print(
            f"95th percentile: "
            f"{result['p95_distance_m']:.3f} m"
        )

        print(
            f"Hausdorff distance: "
            f"{result['hausdorff_distance_m']:.3f} m"
        )

        print(
            f"Points within 5 m: "
            f"{result['within_5m_percent']:.2f}%"
        )

        print(
            f"Points within 10 m: "
            f"{result['within_10m_percent']:.2f}%"
        )

        print(
            f"Points within 15 m: "
            f"{result['within_15m_percent']:.2f}%"
        )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETED")
    print("=" * 70)

    print("\nResults saved:")
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()

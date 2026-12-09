
from pathlib import Path
import csv

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from rasterio.transform import array_bounds


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

RESULTS_DIR = BASE_DIR / "Results"
FIGURES_DIR = RESULTS_DIR / "Figures_ocean"

L2A_DIR = (
    PROJECT_DIR
    / "data"
    / "images_l2a_c1_mt_1"
)

L2A_PREFIX = "S2B_T31TDF_20261127T104907_L2A"

SCENARIOS = {
    "A_L2A_original": {
        "title": "A - L2A original",
        "directory": RESULTS_DIR / "A_L2A_original",
        "type": "L2A",
        "geometric": False,
        "color": "red",
        "marker": "o"
    },

    "B_L2A_geometric": {
        "title": "B - L2A geometric correction",
        "directory": RESULTS_DIR / "B_L2A_geometric",
        "type": "L2A",
        "geometric": True,
        "color": "cyan",
        "marker": "s"
    },

    "C_L1C_radiometric": {
        "title": "C - L1C radiometric calibration",
        "directory": RESULTS_DIR / "C_L1C_radiometric",
        "type": "L1C",
        "geometric": False,
        "color": "gold",
        "marker": "^"
    },

    "D_L1C_radiometric_geometric": {
        "title": "D - L1C radiometric + geometric correction",
        "directory": RESULTS_DIR / "D_L1C_radiometric_geometric",
        "type": "L1C",
        "geometric": True,
        "color": "magenta",
        "marker": "x"
    }
}

L2A_RGB_FILES = {
    "B04": f"{L2A_PREFIX}_red.tif",
    "B03": f"{L2A_PREFIX}_green.tif",
    "B02": f"{L2A_PREFIX}_blue.tif"
}


# ============================================================
# READ RASTER
# ============================================================

def read_raster(path):

    if not path.exists():
        raise FileNotFoundError(
            f"File not found:\n{path}"
        )

    with rasterio.open(path) as src:

        data = src.read(1).astype(np.float32)

        valid = src.dataset_mask() > 0

        if src.nodata is not None:
            valid &= data != src.nodata

        metadata = {
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height,
            "scale": src.scales[0],
            "offset": src.offsets[0]
        }

    return data, valid, metadata


# ============================================================
# READ OCEAN MASK AND COASTLINE
# ============================================================

def read_ocean_results(directory):

    ocean_data, valid_ocean, ocean_meta = read_raster(
        directory / "Waterbody_ocean.tif"
    )

    coast_data, valid_coast, coast_meta = read_raster(
        directory / "Coastline_ocean.tif"
    )

    if ocean_data.shape != coast_data.shape:
        raise ValueError(
            "Ocean mask and coastline dimensions differ."
        )

    if ocean_meta["transform"] != coast_meta["transform"]:
        raise ValueError(
            "Ocean mask and coastline transforms differ."
        )

    ocean = (
        (ocean_data == 1)
        & valid_ocean
    )

    coastline = (
        (coast_data == 1)
        & valid_coast
    )

    valid = valid_ocean & valid_coast

    return ocean, coastline, valid, coast_meta


# ============================================================
# DISPLAY STRETCH
# ============================================================

def stretch_channel(values, valid):

    valid_values = values[valid]

    if valid_values.size == 0:
        raise ValueError(
            "No valid values in RGB band."
        )

    low, high = np.percentile(
        valid_values,
        [2, 98]
    )

    if high <= low:
        raise ValueError(
            "Invalid display stretch."
        )

    result = np.zeros(
        values.shape,
        dtype=np.float32
    )

    result[valid] = np.clip(
        (values[valid] - low) / (high - low),
        0,
        1
    )

    return result


# ============================================================
# CHECK GRID COMPATIBILITY
# ============================================================

def check_grid(metadata, reference, scenario_name):

    if metadata["width"] != reference["width"]:
        raise ValueError(
            f"Different raster width in {scenario_name}."
        )

    if metadata["height"] != reference["height"]:
        raise ValueError(
            f"Different raster height in {scenario_name}."
        )

    if metadata["crs"] != reference["crs"]:
        raise ValueError(
            f"Different CRS in {scenario_name}."
        )

    transform = metadata["transform"]
    reference_transform = reference["transform"]

    # Pixel size, rotation and orientation must be identical.
    # Only the origin can differ after geometric correction.
    same_pixel_grid = all(
        np.isclose(a, b)
        for a, b in zip(
            [
                transform.a,
                transform.b,
                transform.d,
                transform.e
            ],
            [
                reference_transform.a,
                reference_transform.b,
                reference_transform.d,
                reference_transform.e
            ]
        )
    )

    if not same_pixel_grid:
        raise ValueError(
            f"Pixel size or orientation differs in {scenario_name}."
        )


# ============================================================
# LOAD RGB BACKGROUND
# ============================================================

def load_rgb(name, config, reference_metadata):

    rgb_bands = []
    rgb_masks = []

    for band in ["B04", "B03", "B02"]:

        # ----------------------------------------------------
        # L2A original RGB
        # ----------------------------------------------------

        if config["type"] == "L2A":

            path = (
                L2A_DIR
                / L2A_RGB_FILES[band]
            )

            values, valid, metadata = read_raster(path)

            # Convert L2A DN to BOA reflectance.
            values = (
                values * metadata["scale"]
                + metadata["offset"]
            )

        # ----------------------------------------------------
        # L1C calibrated RGB
        # ----------------------------------------------------

        else:

            if config["geometric"]:

                filename = (
                    f"{band}_reflectance_geometric.tif"
                )

            else:

                filename = (
                    f"{band}_reflectance.tif"
                )

            path = (
                config["directory"]
                / filename
            )

            values, valid, metadata = read_raster(path)

        # Verify that the pixel arrays can be overlaid.
        check_grid(
            metadata,
            reference_metadata,
            name
        )

        # For B, the source RGB has the original origin.
        # The coastline and reference transform have the
        # corrected origin. The raster pixel values and
        # pixel grid are unchanged, so the same translation
        # is applied to the RGB background through the
        # reference extent used in the figures.

        if (
            config["geometric"]
            and config["type"] == "L2A"
        ):

            print(
                "Applying geometric transform to B RGB background."
            )

        elif metadata["transform"] != reference_metadata["transform"]:

            raise ValueError(
                f"Unexpected affine transform mismatch in {name}, {band}."
            )

        rgb_bands.append(values)
        rgb_masks.append(valid)

    valid_rgb = (
        rgb_masks[0]
        & rgb_masks[1]
        & rgb_masks[2]
    )

    rgb = np.zeros(
        (
            rgb_bands[0].shape[0],
            rgb_bands[0].shape[1],
            3
        ),
        dtype=np.float32
    )

    for channel in range(3):

        rgb[:, :, channel] = stretch_channel(
            rgb_bands[channel],
            valid_rgb
        )

    return rgb


# ============================================================
# COASTLINE PIXELS TO MAP COORDINATES
# ============================================================

def coastline_coordinates(coastline, transform):

    rows, cols = np.where(coastline)

    if rows.size == 0:
        return np.array([]), np.array([])

    xs = (
        transform.c
        + (cols + 0.5) * transform.a
    )

    ys = (
        transform.f
        + (rows + 0.5) * transform.e
    )

    return xs, ys


# ============================================================
# MAP EXTENT
# ============================================================

def get_extent(transform, height, width):

    west, south, east, north = array_bounds(
        height,
        width,
        transform
    )

    return (
        west,
        east,
        south,
        north
    )


# ============================================================
# LOAD ALL SCENARIOS
# ============================================================

def load_all_scenarios():

    results = {}

    for name, config in SCENARIOS.items():

        print("\n" + "=" * 65)
        print("Loading:", config["title"])
        print("=" * 65)

        ocean, coastline, valid, metadata = (
            read_ocean_results(
                config["directory"]
            )
        )

        rgb = load_rgb(
            name,
            config,
            metadata
        )

        if rgb.shape[:2] != coastline.shape:
            raise ValueError(
                f"RGB and coastline dimensions differ in {name}."
            )

        if metadata["crs"].to_string() != "EPSG:32631":
            raise ValueError(
                f"Unexpected CRS in {name}: {metadata['crs']}"
            )

        x, y = coastline_coordinates(
            coastline,
            metadata["transform"]
        )

        extent = get_extent(
            metadata["transform"],
            metadata["height"],
            metadata["width"]
        )

        results[name] = {
            "ocean": ocean,
            "coastline": coastline,
            "valid": valid,
            "rgb": rgb,
            "x": x,
            "y": y,
            "extent": extent,
            "transform": metadata["transform"],
            "crs": metadata["crs"],
            "metadata": metadata
        }

        print(
            "Ocean pixels:",
            np.count_nonzero(ocean)
        )

        print(
            "Coastline pixels:",
            np.count_nonzero(coastline)
        )

        print(
            "Transform:\n",
            metadata["transform"]
        )

    return results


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


def compare_scenarios(results):

    pairs = [
        ("A_L2A_original", "B_L2A_geometric"),
        ("C_L1C_radiometric", "D_L1C_radiometric_geometric"),
        ("A_L2A_original", "C_L1C_radiometric"),
        ("B_L2A_geometric", "D_L1C_radiometric_geometric")
    ]

    rows = []

    print("\n" + "=" * 70)
    print("OCEAN AND COASTLINE COMPARISON")
    print("=" * 70)

    for name_a, name_b in pairs:

        a = results[name_a]
        b = results[name_b]

        common = a["valid"] & b["valid"]

        if not np.any(common):
            raise ValueError(
                f"No common valid pixels: {name_a} and {name_b}"
            )

        ocean_iou = calculate_iou(
            a["ocean"],
            b["ocean"],
            common
        )

        coast_iou = calculate_iou(
            a["coastline"],
            b["coastline"],
            common
        )

        ocean_differences = np.count_nonzero(
            a["ocean"][common] != b["ocean"][common]
        )

        coastline_differences = np.count_nonzero(
            a["coastline"][common] != b["coastline"][common]
        )

        row = {
            "scenario_1": name_a,
            "scenario_2": name_b,
            "common_valid_pixels": int(np.count_nonzero(common)),
            "ocean_IoU_pixelwise": ocean_iou,
            "different_ocean_pixels": int(ocean_differences),
            "coastline_IoU_pixelwise": coast_iou,
            "different_coastline_pixels": int(coastline_differences),
            "transform_1": str(a["transform"]),
            "transform_2": str(b["transform"])
        }

        rows.append(row)

        print(f"\n{name_a} VS {name_b}")

        print(
            f"Ocean pixel-wise IoU: {ocean_iou:.6f}"
        )

        print(
            f"Different ocean pixels: {ocean_differences}"
        )

        print(
            f"Coastline pixel-wise IoU: {coast_iou:.6f}"
        )

        print(
            f"Different coastline pixels: {coastline_differences}"
        )

    output_path = (
        RESULTS_DIR
        / "coastline_ocean_comparison.csv"
    )

    with open(
        output_path,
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

    print("\nComparison saved:")
    print(output_path)

    return rows


# ============================================================
# INDIVIDUAL SCENARIO OVERLAYS
# ============================================================

def create_individual_overlays(results):

    for name, config in SCENARIOS.items():

        item = results[name]

        fig, ax = plt.subplots(
            figsize=(13, 9)
        )

        ax.imshow(
            item["rgb"],
            extent=item["extent"],
            origin="upper",
            interpolation="nearest"
        )

        ax.scatter(
            item["x"],
            item["y"],
            s=5,
            c=config["color"],
            marker=config["marker"],
            linewidths=0,
            label="Sea coastline"
        )

        ax.set_title(
            config["title"] + " - sea only",
            fontsize=14,
            weight="bold"
        )

        ax.set_xlabel(
            "UTM Easting (m) - EPSG:32631"
        )

        ax.set_ylabel(
            "UTM Northing (m) - EPSG:32631"
        )

        ax.set_aspect("equal")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.2, linestyle="--")

        output_path = (
            FIGURES_DIR
            / f"ocean_coastline_{name}.png"
        )

        plt.savefig(
            output_path,
            dpi=230,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", output_path)


# ============================================================
# FOUR-PANEL FIGURE
# ============================================================

def create_four_panel_figure(results):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 12)
    )

    axes = axes.flatten()

    for ax, (name, config) in zip(
        axes,
        SCENARIOS.items()
    ):

        item = results[name]

        ax.imshow(
            item["rgb"],
            extent=item["extent"],
            origin="upper",
            interpolation="nearest"
        )

        ax.scatter(
            item["x"],
            item["y"],
            s=4,
            c=config["color"],
            marker=config["marker"],
            linewidths=0
        )

        ax.set_title(
            config["title"],
            fontsize=12,
            weight="bold"
        )

        ax.set_xlabel("UTM Easting (m)")
        ax.set_ylabel("UTM Northing (m)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.2, linestyle="--")

    fig.suptitle(
        "Castelldefels sea coastline - four scenarios",
        fontsize=16,
        weight="bold"
    )

    fig.tight_layout()

    output_path = (
        FIGURES_DIR
        / "ocean_coastlines_four_scenarios.png"
    )

    plt.savefig(
        output_path,
        dpi=230,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nFour-panel figure saved:")
    print(output_path)


# ============================================================
# ALL COASTLINES OVER L2A RGB
# ============================================================

def create_common_overlay(results):

    base = results["A_L2A_original"]

    fig, ax = plt.subplots(
        figsize=(15, 10)
    )

    ax.imshow(
        base["rgb"],
        extent=base["extent"],
        origin="upper",
        interpolation="nearest"
    )

    for name, config in SCENARIOS.items():

        item = results[name]

        ax.scatter(
            item["x"],
            item["y"],
            s=7,
            c=config["color"],
            marker=config["marker"],
            linewidths=0.7,
            label=config["title"]
        )

    ax.set_title(
        "All sea coastlines over L2A RGB",
        fontsize=15,
        weight="bold"
    )

    ax.set_xlabel(
        "UTM Easting (m) - EPSG:32631"
    )

    ax.set_ylabel(
        "UTM Northing (m) - EPSG:32631"
    )

    ax.set_aspect("equal")

    ax.legend(
        loc="lower right",
        fontsize=9
    )

    ax.grid(
        alpha=0.2,
        linestyle="--"
    )

    output_path = (
        FIGURES_DIR
        / "ocean_coastlines_all_over_L2A.png"
    )

    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nCommon overlay saved:")
    print(output_path)


# ============================================================
# MAP-ONLY COMPARISON
# ============================================================

def create_map_only_comparison(results):

    fig, ax = plt.subplots(
        figsize=(14, 10)
    )

    for name, config in SCENARIOS.items():

        item = results[name]

        ax.scatter(
            item["x"],
            item["y"],
            s=8,
            c=config["color"],
            marker=config["marker"],
            linewidths=0,
            label=config["title"]
        )

    ax.set_title(
        "Sea coastline map comparison - four scenarios",
        fontsize=14,
        weight="bold"
    )

    ax.set_xlabel(
        "UTM Easting (m) - EPSG:32631"
    )

    ax.set_ylabel(
        "UTM Northing (m) - EPSG:32631"
    )

    ax.set_aspect("equal")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="best", fontsize=9)

    output_path = (
        FIGURES_DIR
        / "ocean_coastline_map_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=240,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nMap-only comparison saved:")
    print(output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FINAL SEA COASTLINE VISUALIZATION")
    print("=" * 70)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = load_all_scenarios()

    compare_scenarios(results)

    create_individual_overlays(results)

    create_four_panel_figure(results)

    create_common_overlay(results)

    create_map_only_comparison(results)

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETED")
    print("=" * 70)

    print("\nFigures directory:")
    print(FIGURES_DIR)


if __name__ == "__main__":
    main()

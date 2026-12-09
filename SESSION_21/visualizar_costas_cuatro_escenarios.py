
from pathlib import Path

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from rasterio.transform import array_bounds, xy


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

RESULTS_DIR = BASE_DIR / "Results"
FIGURES_DIR = RESULTS_DIR / "Figures"

L2A_DIR = PROJECT_DIR / "data" / "images_l2a_c1_mt_1"

L2A_PREFIX = "S2B_T31TDF_20261127T104907_L2A"

SCENARIOS = {
    "A_L2A_original": {
        "title": "A - L2A original",
        "directory": RESULTS_DIR / "A_L2A_original",
        "source": "L2A"
    },

    "B_L2A_geometric": {
        "title": "B - L2A geometric correction",
        "directory": RESULTS_DIR / "B_L2A_geometric",
        "source": "L2A"
    },

    "C_L1C_radiometric": {
        "title": "C - L1C radiometric calibration",
        "directory": RESULTS_DIR / "C_L1C_radiometric",
        "source": "L1C_CALIBRATED"
    },

    "D_L1C_radiometric_geometric": {
        "title": "D - L1C radiometric + geometric correction",
        "directory": RESULTS_DIR / "D_L1C_radiometric_geometric",
        "source": "L1C_CALIBRATED"
    }
}

# RGB order: Red, Green, Blue
RGB_BANDS = ["B04", "B03", "B02"]

L2A_FILES = {
    "B02": f"{L2A_PREFIX}_blue.tif",
    "B03": f"{L2A_PREFIX}_green.tif",
    "B04": f"{L2A_PREFIX}_red.tif"
}


# ============================================================
# READ RASTER
# ============================================================

def read_raster(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Raster not found:\n{path}"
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
            "offset": src.offsets[0],
            "profile": src.profile.copy()
        }

    return data, valid, metadata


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
            "Invalid percentile range in RGB band."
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
# LOAD RGB FOR ONE SCENARIO
# ============================================================

def load_rgb(name, config, reference_transform):

    bands = []
    masks = []

    for band in RGB_BANDS:

        # ----------------------------------------------------
        # L2A original reflectance
        # ----------------------------------------------------

        if config["source"] == "L2A":

            path = (
                L2A_DIR
                / L2A_FILES[band]
            )

            raw, valid, metadata = read_raster(path)

            # Convert L2A DN to BOA reflectance.
            values = (
                raw * metadata["scale"]
                + metadata["offset"]
            )

        # ----------------------------------------------------
        # L1C calibrated reflectance
        # ----------------------------------------------------

        else:

            path = (
                config["directory"]
                / f"{band}_reflectance.tif"
            )

            if name == "D_L1C_radiometric_geometric":

                path = (
                    config["directory"]
                    / f"{band}_reflectance_geometric.tif"
                )

            values, valid, metadata = read_raster(path)

        bands.append(values)
        masks.append(valid)

    # All RGB bands must have the same dimensions.
    shape = bands[0].shape

    for band in bands:

        if band.shape != shape:
            raise ValueError(
                f"RGB bands have different dimensions in {name}."
            )

    valid_rgb = (
        masks[0]
        & masks[1]
        & masks[2]
    )

    rgb = np.zeros(
        (shape[0], shape[1], 3),
        dtype=np.float32
    )

    for channel in range(3):

        rgb[:, :, channel] = stretch_channel(
            bands[channel],
            valid_rgb
        )

    # For B and D, use the transform stored in that
    # scenario's NDWI/coastline raster, because the
    # geometric correction changes georeferencing only.
    return rgb, valid_rgb, reference_transform


# ============================================================
# READ COASTLINE
# ============================================================

def read_coastline(directory):

    path = directory / "Coastline.tif"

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

        metadata = {
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height
        }

    return coastline, metadata


# ============================================================
# COASTLINE PIXELS TO MAP COORDINATES
# ============================================================

def coastline_coordinates(coastline, transform):

    rows, cols = np.where(coastline)

    if rows.size == 0:
        return np.array([]), np.array([])

    xs, ys = xy(
        transform,
        rows,
        cols,
        offset="center"
    )

    return (
        np.asarray(xs),
        np.asarray(ys)
    )


# ============================================================
# GET MAP EXTENT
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
# PROCESS EACH SCENARIO
# ============================================================

def process_scenario(name, config):

    print("\n" + "=" * 65)
    print(config["title"])
    print("=" * 65)

    coastline, metadata = read_coastline(
        config["directory"]
    )

    transform = metadata["transform"]

    rgb, valid_rgb, _ = load_rgb(
        name,
        config,
        transform
    )

    if rgb.shape[:2] != coastline.shape:
        raise ValueError(
            f"Image and coastline dimensions differ in {name}."
        )

    if metadata["crs"].to_string() != "EPSG:32631":
        raise ValueError(
            f"Unexpected CRS in {name}: {metadata['crs']}"
        )

    x_coast, y_coast = coastline_coordinates(
        coastline,
        transform
    )

    extent = get_extent(
        transform,
        metadata["height"],
        metadata["width"]
    )

    # --------------------------------------------------------
    # Individual RGB overlay
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    ax.imshow(
        rgb,
        extent=extent,
        origin="upper",
        interpolation="nearest"
    )

    ax.scatter(
        x_coast,
        y_coast,
        s=5,
        c="red",
        marker="s",
        linewidths=0,
        label="Estimated coastline"
    )

    ax.set_title(
        config["title"],
        fontsize=14,
        weight="bold"
    )

    ax.set_xlabel(
        "UTM Easting (m) - EPSG:32631"
    )

    ax.set_ylabel(
        "UTM Northing (m) - EPSG:32631"
    )

    ax.legend(
        loc="lower right"
    )

    ax.set_aspect("equal")

    ax.grid(
        linestyle="--",
        alpha=0.25
    )

    output_path = (
        FIGURES_DIR
        / f"coastline_overlay_{name}.png"
    )

    plt.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Overlay saved:\n{output_path}")

    return {
        "rgb": rgb,
        "coastline": coastline,
        "x": x_coast,
        "y": y_coast,
        "transform": transform,
        "extent": extent,
        "metadata": metadata
    }


# ============================================================
# FOUR INDIVIDUAL PANELS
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
            c="red",
            marker="s",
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

        ax.grid(
            linestyle="--",
            alpha=0.2
        )

    fig.suptitle(
        "Castelldefels coastline - four scenarios",
        fontsize=16,
        weight="bold"
    )

    fig.tight_layout()

    output_path = (
        FIGURES_DIR
        / "coastline_overlays_four_scenarios.png"
    )

    plt.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nFour-panel overlay saved:\n{output_path}"
    )


# ============================================================
# COMMON L2A BACKGROUND + FOUR COASTLINES
# ============================================================

def create_common_satellite_overlay(results):

    base = results["A_L2A_original"]

    fig, ax = plt.subplots(
        figsize=(14, 10)
    )

    ax.imshow(
        base["rgb"],
        extent=base["extent"],
        origin="upper",
        interpolation="nearest"
    )

    colors = {
        "A_L2A_original": "red",
        "B_L2A_geometric": "cyan",
        "C_L1C_radiometric": "yellow",
        "D_L1C_radiometric_geometric": "magenta"
    }

    for name, config in SCENARIOS.items():

        item = results[name]

        ax.scatter(
            item["x"],
            item["y"],
            s=5,
            c=colors[name],
            marker="s",
            linewidths=0,
            label=config["title"]
        )

    ax.set_title(
        "All estimated coastlines over L2A RGB",
        fontsize=14,
        weight="bold"
    )

    ax.set_xlabel(
        "UTM Easting (m) - EPSG:32631"
    )

    ax.set_ylabel(
        "UTM Northing (m) - EPSG:32631"
    )

    ax.legend(
        loc="lower right",
        fontsize=9
    )

    ax.set_aspect("equal")

    ax.grid(
        linestyle="--",
        alpha=0.25
    )

    output_path = (
        FIGURES_DIR
        / "coastline_all_scenarios_on_L2A.png"
    )

    plt.savefig(
        output_path,
        dpi=240,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nCommon satellite overlay saved:\n{output_path}"
    )


# ============================================================
# MAP-ONLY COMPARISON
# ============================================================

def create_map_only_comparison(results):

    fig, ax = plt.subplots(
        figsize=(14, 10)
    )

    colors = {
        "A_L2A_original": "red",
        "B_L2A_geometric": "cyan",
        "C_L1C_radiometric": "orange",
        "D_L1C_radiometric_geometric": "magenta"
    }

    for name, config in SCENARIOS.items():

        item = results[name]

        ax.scatter(
            item["x"],
            item["y"],
            s=8,
            c=colors[name],
            marker="s",
            linewidths=0,
            label=config["title"]
        )

    ax.set_title(
        "Coastline map comparison - all scenarios",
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

    ax.grid(
        linestyle="--",
        alpha=0.4
    )

    ax.legend(
        loc="best",
        fontsize=9
    )

    output_path = (
        FIGURES_DIR
        / "coastline_map_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=240,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nMap-only comparison saved:\n{output_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("VISUAL COMPARISON OF THE FOUR COASTLINES")
    print("=" * 65)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {}

    for name, config in SCENARIOS.items():

        results[name] = process_scenario(
            name,
            config
        )

    print("\nCreating four-panel figure...")

    create_four_panel_figure(
        results
    )

    print("\nCreating common satellite overlay...")

    create_common_satellite_overlay(
        results
    )

    print("\nCreating map-only comparison...")

    create_map_only_comparison(
        results
    )

    print("\n" + "=" * 65)
    print("VISUALIZATION COMPLETED")
    print("=" * 65)

    print("\nFigures directory:")
    print(FIGURES_DIR)


if __name__ == "__main__":
    main()

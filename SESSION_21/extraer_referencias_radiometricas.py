
from pathlib import Path
import csv

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from rasterio.warp import transform
from rasterio.transform import rowcol, xy


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

L1C_DIR = PROJECT_DIR / "data" / "images_l1c_mt_1"
L2A_DIR = PROJECT_DIR / "data" / "images_l2a_c1_mt_1"
DATA_DIR = BASE_DIR / "Data"

RESULTS_DIR = (
    BASE_DIR / "Results" / "radiometric_calibration"
)

L1C_PREFIX = "S2B_31TDF_20261127_0_L1C"
L2A_PREFIX = "S2B_T31TDF_20261127T104907_L2A"

# Original TCI first, to match the original L1C geometry.
TCI_CANDIDATES = [
    DATA_DIR / "S2L2Ax10_T31TDF-4add25bb9-20261127_TCI.tif",
    DATA_DIR / "S2L2A_TCI_corrected.tif"
]

BANDS = {
    "B02": ("blue", "blue"),
    "B03": ("green", "green"),
    "B04": ("red", "red"),
    "B08": ("nir", "nir")
}

L1C_QUANTIFICATION = 10000.0
L1C_OFFSET = -1000.0

CROP_MARGIN_METRES = 100.0
SAMPLE_RADIUS = 0


# ============================================================
# GNSS COORDINATES FROM calibration_session_coordinates
# Latitude, longitude in WGS84
# ============================================================

GNSS_POINTS = [
    (1, 41.275408077, 1.984276522),
    (2, 41.275488653, 1.984576180),
    (3, 41.275317320, 1.984510420),
    (4, 41.275108018, 1.984414470),
    (5, 41.275147307, 1.984537110),
    (6, 41.275218580, 1.984751710),
    (7, 41.275011970, 1.984645950),
    (8, 41.274834660, 1.984552790),
    (9, 41.274919690, 1.984870900),
    (10, 41.275405000, 1.984273830),
    (11, 41.275488170, 1.984577170),
    (12, 41.275124670, 1.984428060)
]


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
# LOAD L1C AND L2A BANDS
# ============================================================

def load_all_bands():

    data = {}
    reference_metadata = None

    for band, (l1c_name, l2a_name) in BANDS.items():

        l1c_path = (
            L1C_DIR / f"{L1C_PREFIX}_{l1c_name}.tif"
        )

        l2a_path = (
            L2A_DIR / f"{L2A_PREFIX}_{l2a_name}.tif"
        )

        l1c, valid_l1c, meta_l1c = read_raster(l1c_path)
        l2a, valid_l2a, meta_l2a = read_raster(l2a_path)

        if l1c.shape != l2a.shape:
            raise ValueError(
                f"Different dimensions in {band}"
            )

        if meta_l1c["transform"] != meta_l2a["transform"]:
            raise ValueError(
                f"Different transforms in {band}"
            )

        if meta_l1c["crs"] != meta_l2a["crs"]:
            raise ValueError(
                f"Different CRS in {band}"
            )

        if not np.isclose(meta_l2a["scale"], 0.0001):
            raise ValueError(
                f"Unexpected L2A scale in {band}"
            )

        if not np.isclose(meta_l2a["offset"], -0.1):
            raise ValueError(
                f"Unexpected L2A offset in {band}"
            )

        data[band] = {
            "l1c": l1c,
            "l2a": l2a,
            "valid": valid_l1c & valid_l2a
        }

        if reference_metadata is None:
            reference_metadata = meta_l1c

    return data, reference_metadata


# ============================================================
# PROJECT GNSS COORDINATES TO ANY CRS
# ============================================================

def project_gnss_points(target_crs):

    lons = [point[2] for point in GNSS_POINTS]
    lats = [point[1] for point in GNSS_POINTS]

    xs, ys = transform(
        "EPSG:4326",
        target_crs,
        lons,
        lats
    )

    points = []

    for (point_id, lat, lon), x, y in zip(
        GNSS_POINTS,
        xs,
        ys
    ):

        points.append({
            "id": point_id,
            "lat": lat,
            "lon": lon,
            "x": float(x),
            "y": float(y)
        })

    return points


# ============================================================
# CREATE RGB FROM L1C
# ============================================================

def create_l1c_rgb(data):

    shape = data["B04"]["l1c"].shape

    rgb = np.zeros(
        (shape[0], shape[1], 3),
        dtype=np.float32
    )

    for channel, band in enumerate(
        ["B04", "B03", "B02"]
    ):

        dn = data[band]["l1c"]
        valid = data[band]["valid"]

        toa = (
            dn + L1C_OFFSET
        ) / L1C_QUANTIFICATION

        values = toa[valid]

        low, high = np.percentile(
            values,
            [2, 98]
        )

        if high <= low:
            raise ValueError(
                f"Invalid display range for {band}"
            )

        rgb[:, :, channel] = np.clip(
            (toa - low) / (high - low),
            0,
            1
        )

        rgb[~valid] = 0

    return rgb


# ============================================================
# LOAD VISUAL IMAGE AND TRANSFORM POINTS TO ITS CRS
# ============================================================

def load_visual_image(data, band_metadata):

    points_band = project_gnss_points(
        band_metadata["crs"]
    )

    for path in TCI_CANDIDATES:

        if not path.exists():
            continue

        print(f"\nChecking TCI:\n{path}")

        with rasterio.open(path) as src:

            # IMPORTANT:
            # Convert GNSS geographic coordinates directly
            # to the CRS of this TCI image.
            points_visual = project_gnss_points(
                src.crs
            )

            inside = []

            for point in points_visual:

                is_inside = (
                    src.bounds.left <= point["x"] <= src.bounds.right
                    and
                    src.bounds.bottom <= point["y"] <= src.bounds.top
                )

                inside.append(is_inside)

            if not all(inside):
                print(
                    "Some GNSS points fall outside this TCI. "
                    "Trying next image."
                )
                continue

            raw = src.read(
                [1, 2, 3],
                masked=True
            ).astype(np.float32)

            rgb = np.zeros(
                (src.height, src.width, 3),
                dtype=np.float32
            )

            for channel in range(3):

                values = raw[channel].compressed()

                if values.size == 0:
                    raise ValueError(
                        "Empty TCI channel."
                    )

                low, high = np.percentile(
                    values,
                    [2, 98]
                )

                if high <= low:
                    raise ValueError(
                        "Invalid TCI display range."
                    )

                channel_data = raw[channel].filled(0)

                rgb[:, :, channel] = np.clip(
                    (channel_data - low) / (high - low),
                    0,
                    1
                )

            invalid = np.any(
                np.ma.getmaskarray(raw),
                axis=0
            )

            rgb[invalid] = 0

            print("Using TCI:", path.name)
            print("TCI CRS:", src.crs)

            return (
                rgb,
                src.transform,
                src.crs,
                points_visual,
                points_band,
                path.name
            )

    # Fallback to the L1C RGB image.
    print(
        "\nNo TCI contains all GNSS points. "
        "Using L1C RGB."
    )

    rgb = create_l1c_rgb(data)

    return (
        rgb,
        band_metadata["transform"],
        band_metadata["crs"],
        points_band,
        points_band,
        "L1C_RGB"
    )


# ============================================================
# CALCULATE CROP IN THE VISUAL IMAGE CRS
# ============================================================

def calculate_crop(
    rgb,
    image_transform,
    points_visual
):

    rows = []
    cols = []

    for point in points_visual:

        # Here point coordinates and image transform
        # are now in exactly the SAME CRS.
        row, col = rowcol(
            image_transform,
            point["x"],
            point["y"]
        )

        rows.append(row)
        cols.append(col)

    min_row = min(rows)
    max_row = max(rows)

    min_col = min(cols)
    max_col = max(cols)

    pixel_height = abs(image_transform.e)
    pixel_width = abs(image_transform.a)

    if pixel_height == 0 or pixel_width == 0:
        raise ValueError(
            "Invalid image pixel size."
        )

    margin_rows = int(
        np.ceil(
            CROP_MARGIN_METRES / pixel_height
        )
    )

    margin_cols = int(
        np.ceil(
            CROP_MARGIN_METRES / pixel_width
        )
    )

    row0 = max(
        0,
        min_row - margin_rows
    )

    row1 = min(
        rgb.shape[0],
        max_row + margin_rows + 1
    )

    col0 = max(
        0,
        min_col - margin_cols
    )

    col1 = min(
        rgb.shape[1],
        max_col + margin_cols + 1
    )

    if row1 <= row0 or col1 <= col0:
        raise ValueError(
            "Invalid image crop. "
            "The transformed points do not overlap the TCI."
        )

    return row0, row1, col0, col1


# ============================================================
# DISPLAY CROPPED AREA AND SELECT TWO SHEETS
# ============================================================

def show_gnss_crop_and_select(
    rgb,
    visual_transform,
    visual_crs,
    points_visual,
    band_metadata
):

    row0, row1, col0, col1 = calculate_crop(
        rgb,
        visual_transform,
        points_visual
    )

    crop = rgb[
        row0:row1,
        col0:col1
    ]

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig, ax = plt.subplots(
        figsize=(14, 11)
    )

    ax.imshow(
        crop,
        origin="upper",
        interpolation="nearest"
    )

    # Show the GNSS points over the crop.
    for point in points_visual:

        global_row, global_col = rowcol(
            visual_transform,
            point["x"],
            point["y"]
        )

        local_row = global_row - row0
        local_col = global_col - col0

        if not (
            0 <= local_row < crop.shape[0]
            and 0 <= local_col < crop.shape[1]
        ):
            continue

        if point["id"] <= 9:

            ax.scatter(
                local_col,
                local_row,
                s=85,
                marker="o",
                color="red",
                edgecolors="white",
                linewidths=1.2
            )

            ax.text(
                local_col + 2,
                local_row - 2,
                str(point["id"]),
                color="yellow",
                fontsize=10,
                weight="bold"
            )

        else:

            ax.scatter(
                local_col,
                local_row,
                s=65,
                marker="x",
                color="cyan",
                linewidths=1.5
            )

    ax.set_title(
        "GNSS AREA - click DARK sheet first, BRIGHT sheet second"
    )

    ax.set_xlabel("Image column in crop")
    ax.set_ylabel("Image row in crop")

    ax.grid(alpha=0.15)

    preview_path = (
        RESULTS_DIR /
        "coordinate_crop_preview.png"
    )

    plt.savefig(
        preview_path,
        dpi=220,
        bbox_inches="tight"
    )

    print("\n" + "=" * 60)
    print("GNSS CROP")
    print("=" * 60)

    print("Visual CRS:", visual_crs)
    print(f"Rows: {row0} to {row1}")
    print(f"Columns: {col0} to {col1}")
    print("Crop size:", crop.shape)
    print("Preview saved:", preview_path)

    print("\nClick two points in the image:")
    print("  1. Centre of the DARK sheet.")
    print("  2. Centre of the BRIGHT sheet.")

    print(
        "\nIf the sheets are not visible, close the window "
        "without selecting points."
    )

    clicks = plt.ginput(
        2,
        timeout=0,
        show_clicks=True
    )

    plt.close(fig)

    if len(clicks) != 2:
        raise RuntimeError(
            "Two points were not selected. "
            "No calibration values have been saved."
        )

    selected = {}

    for label, (local_col, local_row) in zip(
        ["dark", "bright"],
        clicks
    ):

        visual_row = int(round(local_row)) + row0
        visual_col = int(round(local_col)) + col0

        # Convert clicked pixel centre to map coordinates
        x_visual, y_visual = xy(
            visual_transform,
            visual_row,
            visual_col,
            offset="center"
        )

        # Transform from TCI CRS to spectral band CRS
        x_band, y_band = transform(
            visual_crs,
            band_metadata["crs"],
            [x_visual],
            [y_visual]
        )

        spectral_row, spectral_col = rowcol(
            band_metadata["transform"],
            x_band[0],
            y_band[0]
        )

        if not (
            0 <= spectral_row < band_metadata["height"]
            and
            0 <= spectral_col < band_metadata["width"]
        ):
            raise ValueError(
                f"The selected {label} sheet is outside "
                "the L1C/L2A spectral image."
            )

        selected[label] = {
            "row": int(spectral_row),
            "col": int(spectral_col),
            "x": float(x_band[0]),
            "y": float(y_band[0])
        }

    return selected


# ============================================================
# EXTRACT PIXEL VALUES
# ============================================================

def extract_sample(data, point):

    row = point["row"]
    col = point["col"]

    radius = SAMPLE_RADIUS

    height, width = data["B02"]["l1c"].shape

    r0 = max(0, row - radius)
    r1 = min(height, row + radius + 1)

    c0 = max(0, col - radius)
    c1 = min(width, col + radius + 1)

    samples = {}

    for band in BANDS:

        item = data[band]

        l1c_patch = item["l1c"][r0:r1, c0:c1]
        l2a_patch = item["l2a"][r0:r1, c0:c1]

        valid_patch = item["valid"][r0:r1, c0:c1]

        l1c_values = l1c_patch[valid_patch]
        l2a_values = l2a_patch[valid_patch]

        if l1c_values.size == 0:
            raise ValueError(
                f"No valid pixels for {band} at "
                f"row={row}, col={col}."
            )

        dn_median = float(
            np.median(l1c_values)
        )

        toa_median = float(
            np.median(
                (
                    l1c_values + L1C_OFFSET
                ) / L1C_QUANTIFICATION
            )
        )

        boa_median = float(
            np.median(
                l2a_values * 0.0001 - 0.1
            )
        )

        samples[band] = {
            "l1c_dn": dn_median,
            "l1c_toa": toa_median,
            "l2a_boa": boa_median,
            "pixel_count": int(l1c_values.size)
        }

    return samples


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(data, selected):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dark_samples = extract_sample(
        data,
        selected["dark"]
    )

    bright_samples = extract_sample(
        data,
        selected["bright"]
    )

    sample_rows = []
    config_rows = []

    for label, samples in [
        ("dark", dark_samples),
        ("bright", bright_samples)
    ]:

        point = selected[label]

        for band in BANDS:

            values = samples[band]

            sample_rows.append({
                "target": label,
                "band": band,
                "pixel_row": point["row"],
                "pixel_col": point["col"],
                "utm_x": point["x"],
                "utm_y": point["y"],
                "sample_pixels": values["pixel_count"],
                "l1c_dn": values["l1c_dn"],
                "l1c_toa": values["l1c_toa"],
                "l2a_boa": values["l2a_boa"]
            })

    for band, (l1c_name, _) in BANDS.items():

        dark = dark_samples[band]
        bright = bright_samples[band]

        if np.isclose(
            dark["l1c_dn"],
            bright["l1c_dn"]
        ):
            raise ValueError(
                f"Dark and bright DN are too similar in {band}."
            )

        config_rows.append({
            "band": band,
            "input_tif": (
                Path("..")
                / "data"
                / "images_l1c_mt_1"
                / f"{L1C_PREFIX}_{l1c_name}.tif"
            ).as_posix(),
            "dn_dark": dark["l1c_dn"],
            "dn_bright": bright["l1c_dn"],
            "rho_dark": dark["l2a_boa"],
            "rho_bright": bright["l2a_boa"],
            "output_tif": (
                Path("Results")
                / "C_L1C_radiometric"
                / f"{band}_reflectance.tif"
            ).as_posix()
        })

    samples_path = (
        RESULTS_DIR /
        "radiometric_reference_samples.csv"
    )

    with open(
        samples_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(sample_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(sample_rows)

    config_path = (
        BASE_DIR /
        "radiometric_calibration_config.csv"
    )

    with open(
        config_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(config_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(config_rows)

    print("\n" + "=" * 60)
    print("RADIOMETRIC REFERENCE VALUES")
    print("=" * 60)

    for label, samples in [
        ("DARK", dark_samples),
        ("BRIGHT", bright_samples)
    ]:

        print(f"\n{label} SHEET")

        for band in BANDS:

            item = samples[band]

            print(
                f"{band}: "
                f"L1C DN={item['l1c_dn']:.2f}, "
                f"TOA={item['l1c_toa']:.5f}, "
                f"L2A BOA={item['l2a_boa']:.5f}"
            )

    print("\n" + "=" * 60)
    print("FILES CREATED")
    print("=" * 60)

    print(f"\nSamples:\n{samples_path}")
    print(f"\nCalibration config:\n{config_path}")

    print("\nEmpirical transfer:")
    print("L1C raw DN -> L2A BOA reflectance")

    print("\nThis is not an absolute laboratory calibration.")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("RADIOMETRIC CALIBRATION - GNSS LOCATION")
    print("=" * 60)

    print("\nLoading L1C and L2A bands...")

    data, band_metadata = load_all_bands()

    print("All L1C and L2A bands are aligned.")

    print("\nProjecting GNSS points...")

    (
        rgb,
        visual_transform,
        visual_crs,
        points_visual,
        points_band,
        image_name
    ) = load_visual_image(
        data,
        band_metadata
    )

    print("\nVisual source:", image_name)
    print("Visual CRS:", visual_crs)
    print("Spectral CRS:", band_metadata["crs"])

    print("\nGNSS positions in the visual CRS:")

    for point in points_visual:

        print(
            f"Point {point['id']:02d}: "
            f"X={point['x']:.2f}, "
            f"Y={point['y']:.2f}"
        )

    selected = show_gnss_crop_and_select(
        rgb,
        visual_transform,
        visual_crs,
        points_visual,
        band_metadata
    )

    save_results(
        data,
        selected
    )

    print("\nPROCESS COMPLETED")


if __name__ == "__main__":
    main()

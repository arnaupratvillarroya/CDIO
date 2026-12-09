
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PHOTOS_DIR = BASE_DIR / "Data" / "Calibration_photos"

PHOTO_PATH = PHOTOS_DIR / "dark_bright_same_photo.webp.jpeg"

OUTPUT_CSV = PHOTOS_DIR / "photo_analysis_combined.csv"
OUTPUT_IMAGE = PHOTOS_DIR / "photo_ROI_selection.png"

CHANNELS = ["R", "G", "B"]


# ==========================================
# 2. SRGB TO LINEAR RGB
# ==========================================

def srgb_to_linear(image):

    image = image.astype(np.float64) / 255.0

    return np.where(
        image <= 0.04045,
        image / 12.92,
        ((image + 0.055) / 1.055) ** 2.4
    )


# ==========================================
# 3. SELECT REGION OF INTEREST
# ==========================================

def select_roi(image, title):

    fig, ax = plt.subplots(figsize=(8, 10))

    ax.imshow(image)

    ax.set_title(
        f"{title}\n"
        "Select two opposite corners of the ROI"
    )

    ax.axis("off")
    plt.tight_layout()

    points = plt.ginput(
        2,
        timeout=0,
        show_clicks=True
    )

    plt.close(fig)

    if len(points) != 2:
        raise ValueError(
            "Two clicks are required."
        )

    x1, y1 = points[0]
    x2, y2 = points[1]

    x_min = max(0, min(int(x1), int(x2)))
    x_max = min(image.shape[1], max(int(x1), int(x2)))

    y_min = max(0, min(int(y1), int(y2)))
    y_max = min(image.shape[0], max(int(y1), int(y2)))

    if x_max - x_min < 10 or y_max - y_min < 10:
        raise ValueError(
            "ROI is too small. Select a larger area."
        )

    roi = image[y_min:y_max, x_min:x_max]

    coordinates = (
        x_min, y_min, x_max, y_max
    )

    print(
        f"ROI coordinates: "
        f"x={x_min}:{x_max}, "
        f"y={y_min}:{y_max}"
    )

    print(
        f"ROI dimensions: "
        f"{x_max-x_min} x {y_max-y_min}"
    )

    return roi, coordinates


# ==========================================
# 4. ANALYSE ROI
# ==========================================

def analyse_roi(name, roi, coordinates):

    flat = roi.reshape(-1, 3)

    print("\n========================================")
    print(f"{name.upper()} SHEET")
    print("========================================")

    row = {
        "sheet": name,
        "roi_pixels": len(flat)
    }

    for i, channel in enumerate(CHANNELS):

        values = flat[:, i]

        p2, median, p98 = np.percentile(
            values, [2, 50, 98]
        )

        print(f"\n{channel} channel:")
        print(f"Minimum: {values.min()}")
        print(f"Maximum: {values.max()}")
        print(f"Mean: {values.mean():.3f}")
        print(f"Median: {median:.3f}")
        print(f"Standard deviation: {values.std():.3f}")
        print(f"P2: {p2:.3f}")
        print(f"P98: {p98:.3f}")

        row[f"{channel}_mean"] = values.mean()
        row[f"{channel}_median"] = median
        row[f"{channel}_std"] = values.std()
        row[f"{channel}_p2"] = p2
        row[f"{channel}_p98"] = p98

    # Encoded sRGB luminance
    luminance = (
        0.2126 * flat[:, 0]
        + 0.7152 * flat[:, 1]
        + 0.0722 * flat[:, 2]
    )

    median_y = float(np.median(luminance))

    # Linearized sRGB luminance
    linear_rgb = srgb_to_linear(roi)

    linear_luminance = (
        0.2126 * linear_rgb[:, :, 0]
        + 0.7152 * linear_rgb[:, :, 1]
        + 0.0722 * linear_rgb[:, :, 2]
    )

    linear_median = float(
        np.median(linear_luminance)
    )

    # Clipping percentage
    clipped = np.any(
        (roi == 0) | (roi == 255),
        axis=2
    )

    clipping_percentage = (
        100 * np.mean(clipped)
    )

    print("\nLuminance statistics:")
    print(f"Mean: {luminance.mean():.3f}")
    print(f"Median: {median_y:.3f}")
    print(f"Normalized: {median_y/255:.5f}")

    print(
        f"Linearized sRGB median: "
        f"{linear_median:.5f}"
    )

    print(
        f"Pixels with clipping: "
        f"{clipping_percentage:.2f}%"
    )

    row["median_luminance"] = median_y
    row["normalized_brightness"] = median_y / 255
    row["linearized_srgb_luminance"] = linear_median
    row["clipping_percentage"] = clipping_percentage

    row["x_min"] = coordinates[0]
    row["y_min"] = coordinates[1]
    row["x_max"] = coordinates[2]
    row["y_max"] = coordinates[3]

    return row


# ==========================================
# 5. MAIN
# ==========================================

def main():

    if not PHOTO_PATH.exists():
        raise FileNotFoundError(
            f"Photograph not found: {PHOTO_PATH}"
        )

    print("Opening photograph:", PHOTO_PATH.name)

    with Image.open(PHOTO_PATH) as im:

        print("Detected format:", im.format)
        print("Original mode:", im.mode)
        print("Dimensions:", im.size)

        image = np.array(im.convert("RGB"))

    # Select dark and bright regions
    dark_roi, dark_coordinates = select_roi(
        image,
        "DARK SHEET - LEFT SIDE"
    )

    bright_roi, bright_coordinates = select_roi(
        image,
        "BRIGHT SHEET - RIGHT SIDE"
    )

    # Analyse both regions
    dark_results = analyse_roi(
        "dark",
        dark_roi,
        dark_coordinates
    )

    bright_results = analyse_roi(
        "bright",
        bright_roi,
        bright_coordinates
    )

    # Save CSV
    df = pd.DataFrame([
        dark_results,
        bright_results
    ])

    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # Save selection preview
    fig, ax = plt.subplots(figsize=(8, 10))

    ax.imshow(image)

    ax.add_patch(
        Rectangle(
            (dark_coordinates[0], dark_coordinates[1]),
            dark_coordinates[2] - dark_coordinates[0],
            dark_coordinates[3] - dark_coordinates[1],
            linewidth=2,
            edgecolor="red",
            facecolor="none"
        )
    )

    ax.add_patch(
        Rectangle(
            (bright_coordinates[0], bright_coordinates[1]),
            bright_coordinates[2] - bright_coordinates[0],
            bright_coordinates[3] - bright_coordinates[1],
            linewidth=2,
            edgecolor="lime",
            facecolor="none"
        )
    )

    ax.set_title(
        "Selected ROIs: Red = Dark | Green = Bright"
    )

    ax.axis("off")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_IMAGE,
        dpi=200
    )

    plt.close(fig)

    print("\n========================================")
    print("COMBINED PHOTO ANALYSIS COMPLETED")
    print("========================================")

    print(
        df[
            [
                "sheet",
                "median_luminance",
                "normalized_brightness",
                "linearized_srgb_luminance",
                "clipping_percentage"
            ]
        ].to_string(index=False)
    )

    print("\nCSV saved:", OUTPUT_CSV)
    print("ROI preview saved:", OUTPUT_IMAGE)

    print(
        "\nIMPORTANT: These values describe "
        "relative photograph brightness, "
        "not physical reflectance."
    )


if __name__ == "__main__":
    main()

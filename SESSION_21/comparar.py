"""Measure image-to-GNSS offsets for the Session 21 calibration targets.

Run from any working directory:
    python comparar.py --image original
    python comparar.py --image corrected --output distancies_corregida.csv

The script opens a small RGB window around each GNSS coordinate. Click the
corresponding target centre up to --clicks times, then press Enter to finish
that target early. Right-click removes the last click.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
DEFAULT_POINTS = BASE_DIR / "punts_gnss.csv"
DEFAULT_ORIGINAL = DATA_DIR / "S2L2Ax10_T31TDF-4add25bb9-20261127_TCI.tif"
DEFAULT_CORRECTED = DATA_DIR / "S2L2A_TCI_corrected.tif"
METRIC_CRS = "EPSG:25831"


def stretch_rgb(rgb: np.ndarray, masks: np.ndarray | None = None) -> np.ndarray:
    """Apply a separate 2-98 percentile contrast stretch to RGB channels."""
    result = np.zeros(rgb.shape, dtype=np.float32)
    for band in range(3):
        values = rgb[:, :, band]
        valid = np.isfinite(values)
        if masks is not None:
            valid &= masks[:, :, band] > 0
        if not np.any(valid):
            continue
        low, high = np.percentile(values[valid], (2, 98))
        if high <= low:
            high = low + 1.0
        result[:, :, band] = np.clip((values - low) / (high - low), 0.0, 1.0)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare GNSS coordinates with clicked image targets.")
    parser.add_argument("--image", choices=("original", "corrected"), default="original")
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--exclude", nargs="*", default=["G3"],
                        help="Point names to exclude (default: G3, the SPP point).")
    parser.add_argument("--half-window", type=int, default=40,
                        help="Half-size of the displayed image window in pixels.")
    parser.add_argument("--clicks", type=int, default=5,
                        help="Maximum number of clicks per target.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = DEFAULT_ORIGINAL if args.image == "original" else DEFAULT_CORRECTED
    default_output_name = "distancies_equip.csv" if args.image == "original" else "distancies_corregida.csv"
    output_path = args.output or (BASE_DIR / default_output_name)
    if not output_path.is_absolute():
        raise ValueError("--output debe ser una ruta absoluta. La ruta por defecto ya está configurada.")
    if not args.points.is_absolute():
        raise ValueError("--points debe ser una ruta absoluta. La ruta por defecto ya está configurada.")

    for path, label in ((image_path, "image"), (args.points, "point CSV")):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
    if args.half_window < 1 or args.clicks < 1:
        raise ValueError("--half-window and --clicks must be positive integers.")

    points = pd.read_csv(args.points)
    required = {"nom", "lat", "lon", "metode"}
    missing = required.difference(points.columns)
    if missing:
        raise ValueError(f"The point CSV is missing columns: {', '.join(sorted(missing))}")
    points = points[~points["nom"].astype(str).isin(args.exclude)].copy()
    if points.empty:
        raise ValueError("No GNSS points remain after applying --exclude.")

    rows: list[dict[str, object]] = []

    with rasterio.open(image_path) as src:
        if src.count < 3:
            raise ValueError(f"Expected an RGB image with at least 3 bands; found {src.count}.")
        if src.crs is None:
            raise ValueError("The image has no CRS; GNSS/image distances cannot be calculated.")

        wgs84_to_image = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        wgs84_to_metric = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)
        image_to_metric = Transformer.from_crs(src.crs, METRIC_CRS, always_xy=True)

        print(f"Image: {image_path}")
        print(f"CRS: {src.crs}; size: {src.width} x {src.height}; bands: {src.count}")
        print(f"Points to measure: {len(points)}; excluded: {args.exclude}")

        for _, point in points.iterrows():
            name = str(point["nom"])
            lat, lon = float(point["lat"]), float(point["lon"])
            x_image, y_image = wgs84_to_image.transform(lon, lat)
            x_gnss, y_gnss = wgs84_to_metric.transform(lon, lat)
            row_gnss, col_gnss = src.index(x_image, y_image)

            if not (0 <= row_gnss < src.height and 0 <= col_gnss < src.width):
                print(f"{name}: GNSS point is outside the image; skipped.")
                continue

            row0 = max(row_gnss - args.half_window, 0)
            row1 = min(row_gnss + args.half_window + 1, src.height)
            col0 = max(col_gnss - args.half_window, 0)
            col1 = min(col_gnss + args.half_window + 1, src.width)
            window = Window(col0, row0, col1 - col0, row1 - row0)
            rgb = src.read([1, 2, 3], window=window).transpose(1, 2, 0).astype(np.float32)
            masks = src.read_masks([1, 2, 3], window=window).transpose(1, 2, 0)
            display_rgb = stretch_rgb(rgb, masks)

            fig, ax = plt.subplots(figsize=(9, 9))
            ax.imshow(
                display_rgb,
                interpolation="nearest",
                extent=(col0 - 0.5, col1 - 0.5, row1 - 0.5, row0 - 0.5),
            )
            ax.plot(col_gnss, row_gnss, "r+", markersize=18, markeredgewidth=2,
                    label=f"GNSS {name} ({point['metode']})")
            ax.legend(loc="best")
            ax.set_title(f"{name}: up to {args.clicks} clicks; Enter = finish; right click = undo")
            ax.set_xlabel("Image column")
            ax.set_ylabel("Image row")
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.2)
            clicked = plt.ginput(args.clicks, timeout=0, show_clicks=True)
            plt.close(fig)

            if not clicked:
                print(f"{name}: no click; skipped.")
                continue

            clicked_array = np.asarray(clicked, dtype=float)
            clicked_col = float(clicked_array[:, 0].mean())
            clicked_row = float(clicked_array[:, 1].mean())
            dispersion = float(clicked_array.std(axis=0).mean()) if len(clicked_array) > 1 else np.nan

            # Matplotlib coordinates refer to pixel centres; the affine transform
            # uses pixel-corner coordinates, hence the +0.5 offset.
            x_clicked, y_clicked = src.transform * (clicked_col + 0.5, clicked_row + 0.5)
            x_image_metric, y_image_metric = image_to_metric.transform(x_clicked, y_clicked)
            dx = x_image_metric - x_gnss
            dy = y_image_metric - y_gnss

            rows.append({
                "punt": name,
                "metode": point["metode"],
                "n_clics": len(clicked_array),
                "dispersio_clic_px": dispersion,
                "dx_m": dx,
                "dy_m": dy,
                "dist_m": float(np.hypot(dx, dy)),
                "x_gnss_utm": x_gnss,
                "y_gnss_utm": y_gnss,
                "x_img_utm": x_image_metric,
                "y_img_utm": y_image_metric,
            })
            print(f"{name}: {len(clicked_array)} clicks | dx={dx:.2f} m | dy={dy:.2f} m | distance={np.hypot(dx, dy):.2f} m")

    if not rows:
        raise RuntimeError("No points were measured; no output CSV was created.")

    result = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    n = len(result)
    print("\n=== SUMMARY ===")
    print(f"Measured points: {n}")
    for axis in ("dx_m", "dy_m"):
        std = result[axis].std(ddof=1) if n > 1 else np.nan
        stderr = std / np.sqrt(n) if n > 1 else np.nan
        print(f"{axis}: mean={result[axis].mean():.3f} m; median={result[axis].median():.3f} m; std={std:.3f} m; SE={stderr:.3f} m")
    rmse = float(np.sqrt(np.mean(result["dx_m"] ** 2 + result["dy_m"] ** 2)))
    print(f"2D RMSE before correction: {rmse:.3f} m")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()

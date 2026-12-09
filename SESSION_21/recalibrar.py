"""Apply a constant dx/dy geometric correction to the Session 21 RGB GeoTIFF.

Run from any working directory:
    python recalibrar.py --estimator mean
    python recalibrar.py --estimator median

The offsets in distancies_equip.csv are defined as (image coordinate - GNSS
coordinate) in EPSG:25831. Therefore the raster is shifted by (-DX, -DY).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
DEFAULT_IMAGE = DATA_DIR / "S2L2Ax10_T31TDF-4add25bb9-20261127_TCI.tif"
DEFAULT_CSV = BASE_DIR / "distancies_equip.csv"
DEFAULT_OUTPUT = DATA_DIR / "S2L2A_TCI_corrected.tif"
METRIC_CRS = "EPSG:25831"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Geometrically re-calibrate the Sentinel-2 image using dx/dy.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--estimator", choices=("mean", "median"), default="mean",
                        help="Estimator for the common dx/dy offset (default preserves the original mean).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path, label in ((args.image, "input image"), (args.csv, "distance CSV"), (args.output, "output image")):
        if not path.is_absolute():
            raise ValueError(f"{label} must use an absolute path: {path}")
    for path, label in ((args.image, "input image"), (args.csv, "distance CSV")):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")

    df = pd.read_csv(args.csv)
    required = {"dx_m", "dy_m"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"The distance CSV is missing columns: {', '.join(sorted(missing))}")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["dx_m", "dy_m"])
    if df.empty:
        raise ValueError("The distance CSV contains no finite dx/dy measurements.")

    if args.estimator == "mean":
        dx, dy = float(df["dx_m"].mean()), float(df["dy_m"].mean())
    else:
        dx, dy = float(df["dx_m"].median()), float(df["dy_m"].median())

    rmse_before = float(np.sqrt(np.mean(df["dx_m"] ** 2 + df["dy_m"] ** 2)))
    rmse_calibration_residual = float(np.sqrt(np.mean((df["dx_m"] - dx) ** 2 + (df["dy_m"] - dy) ** 2)))

    print(f"Points used: {len(df)}")
    print(f"Estimator: {args.estimator}")
    print(f"DX (image - GNSS): {dx:.3f} m")
    print(f"DY (image - GNSS): {dy:.3f} m")
    print(f"2D RMSE before: {rmse_before:.3f} m")
    print(f"Residual RMSE on the same calibration points after applying this offset: {rmse_calibration_residual:.3f} m")
    print("Note: the last value is an in-sample estimate, not an independent validation.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.image) as src:
        if src.crs is None:
            raise ValueError("The input image has no CRS.")
        image_to_metric = Transformer.from_crs(src.crs, METRIC_CRS, always_xy=True)
        metric_to_image = Transformer.from_crs(METRIC_CRS, src.crs, always_xy=True)

        # Convert the required UTM shift into the image CRS at the raster centre.
        centre_x, centre_y = src.transform * (src.width / 2.0, src.height / 2.0)
        centre_x_m, centre_y_m = image_to_metric.transform(centre_x, centre_y)
        shifted_x, shifted_y = metric_to_image.transform(centre_x_m - dx, centre_y_m - dy)
        shift_x, shift_y = shifted_x - centre_x, shifted_y - centre_y

        profile = src.profile.copy()
        corrected_transform = Affine.translation(shift_x, shift_y) * src.transform
        profile.update(transform=corrected_transform)

        with rasterio.open(args.output, "w", **profile) as dst:
            dst.write(src.read())
            if src.count > 0:
                dst.update_tags(
                    geometric_correction="constant_translation",
                    correction_estimator=args.estimator,
                    dx_utm_m=f"{-dx:.6f}",
                    dy_utm_m=f"{-dy:.6f}",
                    source_offsets_image_minus_gnss_utm_m=f"{dx:.6f},{dy:.6f}",
                )

    print(f"Native-CRS translation: sx={shift_x:.6f}, sy={shift_y:.6f}")
    print(f"Corrected image saved: {args.output}")


if __name__ == "__main__":
    main()

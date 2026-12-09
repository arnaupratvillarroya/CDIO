"""Two-point per-band radiometric calibration template for Session 21.

This implements the linear mapping defined by the dark and bright reference
sheets for each spectral band:

    rho = rho_dark + (DN - DN_dark) * (rho_bright - rho_dark)
                                         / (DN_bright - DN_dark)

Before running it, create/fill radiometric_calibration_config.csv with measured
values for each band. DN values must be extracted from the L1C reference-sheet
pixels; rho values must be derived from the in-situ sheet photographs. Do not
copy example values: this template deliberately contains no invented numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

# Ruta absoluta compartida por todos los miembros del equipo.
BASE_DIR = Path(r"C:\Users\Usuario\Desktop\CDIO\SESSION_21")
CONFIG_CSV = BASE_DIR / "radiometric_calibration_config.csv"

REQUIRED_COLUMNS = {
    "band", "input_tif", "dn_dark", "dn_bright", "rho_dark", "rho_bright", "output_tif"
}


def resolve_project_path(value: str) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        raise ValueError(f"Se requiere una ruta absoluta en el CSV de configuración: {value}")
    return path


def calibrate_band(row: pd.Series) -> Path:
    input_path = resolve_project_path(row["input_tif"])
    output_path = resolve_project_path(row["output_tif"])
    if not input_path.exists():
        raise FileNotFoundError(f"L1C band not found for {row['band']}: {input_path}")

    dn_dark = float(row["dn_dark"])
    dn_bright = float(row["dn_bright"])
    rho_dark = float(row["rho_dark"])
    rho_bright = float(row["rho_bright"])

    if not np.all(np.isfinite([dn_dark, dn_bright, rho_dark, rho_bright])):
        raise ValueError(f"Missing/non-finite calibration values for band {row['band']}.")
    if np.isclose(dn_bright, dn_dark):
        raise ValueError(f"dn_bright and dn_dark are equal for band {row['band']}; cannot fit a line.")

    slope = (rho_bright - rho_dark) / (dn_bright - dn_dark)
    intercept = rho_dark - slope * dn_dark

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(input_path) as src:
        source = src.read(1).astype(np.float32)
        valid = (src.read_masks(1) > 0) & np.isfinite(source)
        if src.nodata is not None:
            valid &= source != src.nodata

        calibrated = np.full(source.shape, np.nan, dtype=np.float32)
        calibrated[valid] = slope * source[valid] + intercept

        profile = src.profile.copy()
        profile.update(dtype="float32", count=1, compress="lzw", nodata=np.float32(-9999.0))
        calibrated[~valid] = -9999.0
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(calibrated, 1)
            dst.update_tags(
                radiometric_calibration="two_point_linear",
                reference_dark_dn=f"{dn_dark:.10g}",
                reference_bright_dn=f"{dn_bright:.10g}",
                reference_dark_reflectance=f"{rho_dark:.10g}",
                reference_bright_reflectance=f"{rho_bright:.10g}",
                slope=f"{slope:.12g}",
                intercept=f"{intercept:.12g}",
            )

    print(f"{row['band']}: slope={slope:.8g}, intercept={intercept:.8g} -> {output_path}")
    return output_path


def main() -> None:
    if not CONFIG_CSV.exists():
        raise FileNotFoundError(
            f"Create {CONFIG_CSV.name} from the supplied template before running this script."
        )

    config = pd.read_csv(CONFIG_CSV)
    missing = REQUIRED_COLUMNS.difference(config.columns)
    if missing:
        raise ValueError(f"Config CSV is missing columns: {', '.join(sorted(missing))}")
    if config.empty:
        raise ValueError("The radiometric calibration config contains no bands.")

    for _, row in config.iterrows():
        calibrate_band(row)

    print("Radiometric calibration completed. Check the outputs before calculating NDWI.")


if __name__ == "__main__":
    main()

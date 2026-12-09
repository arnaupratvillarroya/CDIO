"""Compare geometric residuals before and after re-calibration.

After re-measuring the same target centres on the corrected image, run:
    python resum_calibracio.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BEFORE_CSV = BASE_DIR / "distancies_equip.csv"
AFTER_CSV = BASE_DIR / "distancies_corregida.csv"
OUTPUT_CSV = BASE_DIR / "comparacio_geometrica.csv"


def rmse_2d(df: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean(df["dx_m"] ** 2 + df["dy_m"] ** 2)))


def main() -> None:
    for path in (BEFORE_CSV, AFTER_CSV):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path.name}. First measure the original and corrected images with comparar.py."
            )

    before = pd.read_csv(BEFORE_CSV)
    after = pd.read_csv(AFTER_CSV)
    for df, label in ((before, "original"), (after, "corrected")):
        required = {"punt", "dx_m", "dy_m", "dist_m"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{label} CSV is missing columns: {', '.join(sorted(missing))}")

    joined = before[["punt", "dx_m", "dy_m", "dist_m"]].merge(
        after[["punt", "dx_m", "dy_m", "dist_m"]],
        on="punt", how="inner", suffixes=("_original", "_corrected")
    )
    if joined.empty:
        raise ValueError("The two CSV files have no common point names.")

    joined["improvement_m"] = joined["dist_m_original"] - joined["dist_m_corrected"]
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(OUTPUT_CSV, index=False)

    common_before = before[before["punt"].isin(joined["punt"])]
    common_after = after[after["punt"].isin(joined["punt"])]
    rmse_before = rmse_2d(common_before)
    rmse_after = rmse_2d(common_after)
    change = (rmse_before - rmse_after) / rmse_before * 100 if rmse_before else np.nan

    print(f"Common points compared: {len(joined)}")
    print(f"2D RMSE before:    {rmse_before:.3f} m")
    print(f"2D RMSE corrected: {rmse_after:.3f} m")
    print(f"RMSE reduction:    {change:.1f}%")
    print(f"Median point error before:   {common_before['dist_m'].median():.3f} m")
    print(f"Median point error corrected:{common_after['dist_m'].median():.3f} m")
    print(f"Per-point comparison saved: {OUTPUT_CSV}")
    print("Use the same physical targets and click procedure in both images for a fair comparison.")


if __name__ == "__main__":
    main()

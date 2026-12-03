"""
coastline_distorted.py - Estima la línia de costa a partir de les bandes verd i NIR (NDWI + Otsu)
i en calcula el RMSE contra el ground truth, per a les imatges distorsionades i les originals.

RMSE: per a cada punt del ground truth es mesura la distància al punt més proper de la costa estimada
(així els altres contorns d'aigua de la imatge no inflen l'error).

Si ja teniu el pipeline de la costa del projecte (coastline_estimator.py, validate_ground_truth.py),
podeu fer servir aquest fitxer només com a comparació ràpida o substituir estimate_coastline() per la vostra funció.

Ús:
    python coastline_distorted.py --green g_dist.tif --nir n_dist.tif --gt ground_truth.csv \
        --green-ref g.tif --nir-ref n.tif --plot

El CSV del ground truth ha de tenir les coordenades x,y (mateix CRS que la imatge) a les 2 primeres columnes.
Si no és el mateix CRS, indica'l amb --gt-crs (p.ex. EPSG:25831).
"""
import argparse
import csv

import numpy as np
import rasterio
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu
from skimage.measure import find_contours
import pandas as pd


def read_gt(path):
    for sep in [',', '\t', ';', r'\s+']:
        try:
            df = pd.read_csv(path, sep=sep, engine='python')
            num_df = df.select_dtypes(include=[np.number])
            if len(num_df.columns) >= 2:
                coords = num_df.iloc[:, :2].dropna().values
                if len(coords) > 0:
                    return coords
        except Exception:
            continue
    raise ValueError(f"No s'han pogut carregar les coordenades de: {path}")


def estimate_coastline(green_path, nir_path):
    """Retorna (punts_xy, ndwi, crs). Punts en coordenades del CRS de la imatge."""
    with rasterio.open(green_path) as g, rasterio.open(nir_path) as n:
        green, nir = g.read(1).astype(float), n.read(1).astype(float)
        transform, crs = g.transform, g.crs
    ndwi = (green - nir) / (green + nir + 1e-9)
    ndwi = np.nan_to_num(ndwi, nan=0.0, posinf=0.0, neginf=0.0)
    thr = threshold_otsu(ndwi)
    xy = []
    for c in find_contours(ndwi, thr):
        for r, col in c:
            xy.append(transform * (col + 0.5, r + 0.5))
    return np.array(xy), ndwi, crs, thr


def rmse_to_gt(est_xy, gt_xy):
    d, _ = cKDTree(est_xy).query(gt_xy)
    return float(np.sqrt(np.mean(d ** 2))), float(d.mean()), float(np.median(d)), float(d.max())


def evaluate(label, green, nir, gt_xy_in, gt_crs):
    est, ndwi, crs, thr = estimate_coastline(green, nir)
    gt = gt_xy_in
    if gt_crs and str(crs) != gt_crs:
        from pyproj import Transformer
        tr = Transformer.from_crs(gt_crs, crs, always_xy=True)
        gx, gy = tr.transform(gt[:, 0], gt[:, 1])
        gt = np.column_stack([gx, gy])
    rmse, mean, med, mx = rmse_to_gt(est, gt)
    print(f"{label:<14} llindar Otsu={thr:+.3f} | punts costa={len(est)} | "
          f"RMSE={rmse:.2f} m | mitjana={mean:.2f} m | mediana={med:.2f} m | màx={mx:.2f} m")
    return est, gt, rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--green", required=True, help="banda verda DISTORSIONADA")
    ap.add_argument("--nir", required=True, help="banda NIR DISTORSIONADA")
    ap.add_argument("--green-ref", default=None, help="banda verda original (sense distorsió)")
    ap.add_argument("--nir-ref", default=None, help="banda NIR original (sense distorsió)")
    ap.add_argument("--gt", required=True, help="CSV del ground truth (x,y)")
    ap.add_argument("--gt-crs", default=None, help="CRS del ground truth si és diferent del de la imatge")
    ap.add_argument("--plot", action="store_true", help="desa coastline_comparison.png")
    args = ap.parse_args()

    gt = read_gt(args.gt)
    print(f"Ground truth: {len(gt)} punts\n")

    est_d, gt_d, r_d = evaluate("Distorsionada", args.green, args.nir, gt, args.gt_crs)
    est_r = None
    if args.green_ref and args.nir_ref:
        est_r, gt_r, r_r = evaluate("Original", args.green_ref, args.nir_ref, gt, args.gt_crs)
        print(f"\nDiferència de RMSE (distorsionada - original): {r_d - r_r:+.2f} m")

    if args.plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 8))
        plt.scatter(est_d[:, 0], est_d[:, 1], s=1, c="tab:red", label="Estimada (distorsionada)")
        if est_r is not None:
            plt.scatter(est_r[:, 0], est_r[:, 1], s=1, c="tab:blue", label="Estimada (original)")
        plt.scatter(gt_d[:, 0], gt_d[:, 1], s=4, c="k", label="Ground truth")
        plt.axis("equal")
        plt.legend(markerscale=6)
        plt.title("Línia de costa: estimada vs ground truth")
        plt.savefig("coastline_comparison.png", dpi=150, bbox_inches="tight")
        print("Gràfic: coastline_comparison.png")


if __name__ == "__main__":
    main()
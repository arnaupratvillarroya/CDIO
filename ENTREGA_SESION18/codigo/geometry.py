"""
geometry.py - Error geomètric, RMSE (per banda, per satèl·lit, global) i recalibració.

Substitueix: calcular_rmse_diez_fechas, recalibrar_diez_fechas, recalibrar_geometria,
             coordenadas_centro, localizar_centro.

El centre del target es detecta ajustant un patró de 4 quadrats (2 clars + 2 foscos)
amb precisió de subpíxel. Amb --mode center es fa servir el píxel (10,10) fix, que és
el centre del retall per construcció (error = distància centre del píxel - GT, no informatiu).

Ús:
    python geometry.py --level L2A
    python geometry.py --level L1C --mode detect
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer

LAT_GT, LON_GT = 17.034261, 78.183078
BANDS = ["B02", "B03", "B04", "B08"]


def detect_center(img, radius=7, search=3.0, step=0.05):
    """Retorna (cx, cy) en coordenades de píxel (índex del centre del píxel = enter)."""
    img = img.astype(float)
    n = img.shape[0]
    c = n // 2
    ys, xs = np.mgrid[0:n, 0:n]
    mask = (np.abs(xs - c) <= radius) & (np.abs(ys - c) <= radius)
    vals = img[mask]
    vals = (vals - vals.mean()) / vals.std()

    def soft_sign(u):  # transició suau d'1 píxel d'ample
        return np.clip(2 * u, -1, 1)

    best = (-1.0, float(c), float(c))
    for cy in np.arange(c - search, c + search + step / 2, step):
        for cx in np.arange(c - search, c + search + step / 2, step):
            p = (soft_sign(xs - cx) * soft_sign(ys - cy))[mask]
            p = (p - p.mean()) / p.std()
            score = abs(np.mean(p * vals))  # abs: no importa quins quadrats són clars
            if score > best[0]:
                best = (score, cx, cy)
    return best[1], best[2]


def measure(path, mode):
    """Retorna (x, y, x_gt, y_gt, crs) del centre detectat i del GT en el CRS de la imatge."""
    with rasterio.open(path) as src:
        img = src.read(1)
        if mode == "center":
            cx = cy = img.shape[0] // 2
        else:
            cx, cy = detect_center(img)
        # +0.5: les coordenades de píxel enteres són al centre del píxel
        x, y = src.transform * (cx + 0.5, cy + 0.5)
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        x_gt, y_gt = tr.transform(LON_GT, LAT_GT)
        return x, y, x_gt, y_gt, src.crs.to_string()


def rmse(values):
    v = np.array(values, dtype=float)
    return float(np.sqrt(np.mean(v ** 2))) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["L2A", "L1C"], default="L2A")
    ap.add_argument("--base", default=None, help="carpeta de les escenes (per defecte data/shadnagar_<level>)")
    ap.add_argument("--mode", choices=["detect", "center"], default="detect")
    ap.add_argument("--no-recal", action="store_true", help="només calcula errors")
    args = ap.parse_args()

    base = Path(args.base or f"data/shadnagar_{args.level}")
    rows = []  # escena, banda, crs, x, y, dx, dy, err, err_despres

    print(f"GEOMETRIA {args.level} (mode={args.mode})")
    print("=" * 60)

    for scene in sorted(p for p in base.iterdir() if p.is_dir()):
        entrada = scene / "recorte_ampliado"
        if not (entrada / "B04.tif").exists():
            continue
        out = scene / "recalibrado"
        print(f"\n{scene.name}")

        for band in BANDS:
            f = entrada / f"{band}.tif"
            x, y, x_gt, y_gt, crs = measure(f, args.mode)
            dx, dy = x - x_gt, y - y_gt
            err = float(np.hypot(dx, dy))

            err_after = ""
            if not args.no_recal:
                # Recalibració: desplaçament del georeferenciat per compensar (dx, dy)
                out.mkdir(exist_ok=True)
                with rasterio.open(f) as src:
                    prof = src.profile.copy()
                    prof.update(transform=Affine.translation(-dx, -dy) * src.transform)
                    with rasterio.open(out / f"{band}.tif", "w", **prof) as dst:
                        dst.write(src.read())
                xn, yn, xg, yg, _ = measure(out / f"{band}.tif", args.mode)
                err_after = float(np.hypot(xn - xg, yn - yg))

            rows.append([scene.name, band, crs, x, y, dx, dy, err, err_after])
            print(f"  {band}: dx={dx:+.3f} m  dy={dy:+.3f} m  error={err:.3f} m"
                  + (f"  -> després {err_after:.4f} m" if err_after != "" else ""))

    # ---- RMSE ----
    print("\n" + "=" * 60)
    print("RMSE per banda")
    for b in BANDS:
        print(f"  {b}: {rmse([r[7] for r in rows if r[1] == b]):.3f} m")

    print("RMSE per satèl·lit")
    for s in ["S2A", "S2B", "S2C"]:
        print(f"  {s}: {rmse([r[7] for r in rows if r[0].startswith(s)]):.3f} m")

    print(f"RMSE GLOBAL: {rmse([r[7] for r in rows]):.3f} m")

    # ---- CSV ----
    csv_name = f"resultados_geometria_{args.level}_{args.mode}.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Escena", "Banda", "CRS", "X_detectado", "Y_detectado",
                    "Delta_X", "Delta_Y", "Error_m", "Error_despues_m"])
        w.writerows(rows)
    print(f"\nCSV: {csv_name}")


if __name__ == "__main__":
    main()
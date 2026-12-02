"""
radiometry.py - Calibració radiomètrica empírica: genera una estimació de L2A a partir de L1C.

Mètodes:
  ground : línia empírica (ELM). Es fa servir la reflectància de terra dels panells blanc i negre
           del target (fitxer CSV) per convertir els DN de L1C a reflectància.
  fit    : ajust lineal píxel a píxel L1C -> L2A (només com a referència: fa servir L2A com a veritat,
           per tant NO és una validació independent).

El resultat s'avalua contra la reflectància de L2A (RMSE en unitats de reflectància 0-1).

Format del CSV de terra (reflectància 0-1, una fila per banda):
    band,white,black
    B02,0.xx,0.xx
    B03,...
    B04,...
    B08,...
Si no existeix, es crea una plantilla buida (ground_reflectance_template.csv).

Ús:
    python radiometry.py --l1c-base data/shadnagar_L1C --l2a-base data/FOTOS --method both --ground ground_reflectance.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import rasterio

BANDS = ["B02", "B03", "B04", "B08"]
SCALE = 10000.0


def read(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(float)


def panels(dn, radius=7, lo=10, hi=90):
    """DN representatiu dels panells negre i blanc dins la finestra central."""
    c = dn.shape[0] // 2
    win = dn[c - radius:c + radius + 1, c - radius:c + radius + 1]
    p_lo, p_hi = np.percentile(win, [lo, hi])
    return float(np.median(win[win <= p_lo])), float(np.median(win[win >= p_hi]))


def load_ground(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["white"].strip() and r["black"].strip():
                out[r["band"].strip()] = (float(r["white"]), float(r["black"]))
    return out


def write_template(path="ground_reflectance_template.csv"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["band", "white", "black"])
        for b in BANDS:
            w.writerow([b, "", ""])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1c-base", default="data/shadnagar_L1C")
    ap.add_argument("--l2a-base", default="data/shadnagar_L2A")
    ap.add_argument("--method", choices=["ground", "fit", "both"], default="both")
    ap.add_argument("--ground", default="ground_reflectance.csv")
    ap.add_argument("--offset", type=float, default=1000.0, help="offset de DN (baseline >= 04.00)")
    ap.add_argument("--csv", default="resultados_radiometria.csv")
    args = ap.parse_args()

    l1c_base, l2a_base = Path(args.l1c_base), Path(args.l2a_base)
    do_ground = args.method in ("ground", "both")
    do_fit = args.method in ("fit", "both")

    ground = {}
    if do_ground:
        if Path(args.ground).exists():
            ground = load_ground(args.ground)
        if not ground:
            t = write_template()
            print(f"Falten les reflectàncies de terra. He creat la plantilla {t}: omple-la i passa-la amb --ground.")
            if not do_fit:
                return
            do_ground = False

    scenes = sorted(set(p.name for p in l1c_base.iterdir() if p.is_dir()) &
                    set(p.name for p in l2a_base.iterdir() if p.is_dir()))
    rows = []
    print("{:<13}{:<6}{:<8}{:>12}{:>12}{:>10}".format("Escena", "Banda", "Mètode", "RMSE_refl", "biaix", "extra"))

    for s in scenes:
        for b in BANDS:
            f1 = l1c_base / s / "recorte_ampliado" / f"{b}.tif"
            f2 = l2a_base / s / "recorte_ampliado" / f"{b}.tif"
            if not (f1.exists() and f2.exists()):
                continue
            dn1, dn2 = read(f1), read(f2)
            rho_l2a = (dn2 - args.offset) / SCALE
            rho_l1c = (dn1 - args.offset) / SCALE

            # Referència: L1C sense calibrar
            res0 = rho_l1c - rho_l2a
            rows.append([s, b, "L1C_cru", float(np.sqrt(np.mean(res0 ** 2))), float(res0.mean()), ""])
            print("{:<13}{:<6}{:<8}{:>12.4f}{:>12.4f}{:>10}".format(s, b, "L1C_cru", rows[-1][3], rows[-1][4], ""))

            if do_ground and b in ground:
                rw, rb = ground[b]
                black, white = panels(dn1)
                a = (rw - rb) / (white - black)
                c0 = rb - a * black
                est = a * dn1 + c0
                res = est - rho_l2a
                rows.append([s, b, "ground", float(np.sqrt(np.mean(res ** 2))), float(res.mean()), f"a={a:.2e}"])
                print("{:<13}{:<6}{:<8}{:>12.4f}{:>12.4f}{:>10}".format(s, b, "ground", rows[-1][3], rows[-1][4], rows[-1][5]))

            if do_fit:
                a, c0 = np.polyfit(dn1.ravel(), dn2.ravel(), 1)
                est = (a * dn1 + c0 - args.offset) / SCALE
                res = est - rho_l2a
                rows.append([s, b, "fit", float(np.sqrt(np.mean(res ** 2))), float(res.mean()), f"a={a:.3f}"])
                print("{:<13}{:<6}{:<8}{:>12.4f}{:>12.4f}{:>10}".format(s, b, "fit", rows[-1][3], rows[-1][4], rows[-1][5]))

    print("\nRMSE mitjà per mètode i banda (reflectància)")
    for m in ["L1C_cru", "ground", "fit"]:
        parts = []
        for b in BANDS:
            v = [r[3] for r in rows if r[2] == m and r[1] == b]
            if v:
                parts.append(f"{b}={np.sqrt(np.mean(np.square(v))):.4f}")
        if parts:
            print(f"  {m:<8}", "  ".join(parts))

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Escena", "Banda", "Metode", "RMSE_reflectancia", "Biaix", "Extra"])
        w.writerows(rows)
    print(f"\nCSV: {args.csv}")


if __name__ == "__main__":
    main()
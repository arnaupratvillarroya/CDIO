"""
compare_levels.py - Compara productes Sentinel-2 L1C i L2A.

Part A (ZIP, opcional): mida dels fitxers i subproductes disponibles (p.ex. SCL només a L2A).
Part B (retalls 21x21): tipus de dada, rang de valors i valors als píxels "blancs" i "negres" del target.

Ús:
    python compare_levels.py --input "C:\\ruta\\ZIPs" --l2a-base data/FOTOS --l1c-base data/shadnagar_L1C
    python compare_levels.py --l2a-base data/FOTOS --l1c-base data/shadnagar_L1C      (només part B)
"""
import argparse
import csv
import glob
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import rasterio

BANDS = ["B02", "B03", "B04", "B08"]
TOKEN = re.compile(r"_(B\d\d|B8A|SCL|TCI|AOT|WVP)(?:_(\d+)m)?\.jp2$")


def scene_key(fname):
    return f"{fname[:3]}_{fname[11:19]}"  # p.ex. S2A_20260310


def inspect_zip(path):
    """Retorna (mida comprimida MB, mida descomprimida MB, conjunt de subproductes)."""
    with zipfile.ZipFile(path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
    tags = set()
    for i in infos:
        m = TOKEN.search(i.filename)
        if m:
            tags.add(m.group(1) + (f"_{m.group(2)}m" if m.group(2) else ""))
        if "MSK_CLDPRB" in i.filename:
            tags.add("MSK_CLDPRB")
        if "MSK_CLASSI" in i.filename:
            tags.add("MSK_CLASSI")
    return (os.path.getsize(path) / 1e6,
            sum(i.file_size for i in infos) / 1e6,
            tags)


def part_a(input_dir):
    print("=" * 70)
    print("PART A - ZIP: mides i subproductes")
    print("=" * 70)
    found = {}
    for level in ["L1C", "L2A"]:
        found[level] = {}
        for p in sorted(glob.glob(os.path.join(input_dir, f"S2*_MSI{level}_*.SAFE.zip"))):
            found[level][scene_key(os.path.basename(p))] = p
        print(f"{level}: {len(found[level])} ZIP trobats")

    keys = sorted(set(found["L1C"]) & set(found["L2A"]))
    all_tags = {"L1C": set(), "L2A": set()}
    for k in keys:
        print(f"\n{k}")
        for level in ["L1C", "L2A"]:
            comp, unc, tags = inspect_zip(found[level][k])
            all_tags[level] |= tags
            print(f"  {level}: ZIP {comp:8.1f} MB | descomprimit {unc:8.1f} MB | {len(tags)} subproductes")

    if keys:
        print("\nSubproductes només a L2A:", sorted(all_tags["L2A"] - all_tags["L1C"]))
        print("Subproductes només a L1C:", sorted(all_tags["L1C"] - all_tags["L2A"]))
        print("Subproductes comuns     :", sorted(all_tags["L1C"] & all_tags["L2A"]))


def read_band(path):
    with rasterio.open(path) as src:
        return src.read(1)


def part_b(l1c_base, l2a_base, radius, csv_name):
    print("\n" + "=" * 70)
    print("PART B - Retalls: format i valors")
    print("=" * 70)
    l1c_base, l2a_base = Path(l1c_base), Path(l2a_base)
    scenes = sorted(set(p.name for p in l1c_base.iterdir() if p.is_dir()) &
                    set(p.name for p in l2a_base.iterdir() if p.is_dir()))
    rows = []
    for s in scenes:
        for b in BANDS:
            for level, base in [("L1C", l1c_base), ("L2A", l2a_base)]:
                f = base / s / "recorte_ampliado" / f"{b}.tif"
                if not f.exists():
                    continue
                img = read_band(f)
                c = img.shape[0] // 2
                win = img[c - radius:c + radius + 1, c - radius:c + radius + 1]
                black, white = np.percentile(win, [5, 95])
                rows.append([s, b, level, str(img.dtype), int(img.min()), int(img.max()),
                             round(float(img.mean()), 1), round(float(black), 1),
                             round(float(white), 1), round(os.path.getsize(f) / 1e3, 2)])

    head = ["Escena", "Banda", "Nivell", "dtype", "min", "max", "mitjana", "negre(p5)", "blanc(p95)", "KB"]
    print("{:<13}{:<6}{:<6}{:<8}{:>7}{:>7}{:>9}{:>11}{:>12}{:>8}".format(*head))
    for r in rows:
        print("{:<13}{:<6}{:<6}{:<8}{:>7}{:>7}{:>9}{:>11}{:>12}{:>8}".format(*r))

    for level in ["L1C", "L2A"]:
        sel = [r for r in rows if r[2] == level]
        if sel:
            print(f"\n{level}: negre mitjà {np.mean([r[7] for r in sel]):.0f} | "
                  f"blanc mitjà {np.mean([r[8] for r in sel]):.0f} | "
                  f"rang global {min(r[4] for r in sel)}-{max(r[5] for r in sel)}")
    print("\nNota: des de la baseline 04.00 els valors porten un offset de +1000 (reflectància = (DN-1000)/10000).")

    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    print(f"CSV: {csv_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="carpeta amb els ZIP L1C i L2A (part A)")
    ap.add_argument("--l1c-base", default="data/shadnagar_L1C")
    ap.add_argument("--l2a-base", default="data/shadnagar_L2A")
    ap.add_argument("--radius", type=int, default=7, help="radi de la finestra central per blanc/negre")
    ap.add_argument("--csv", default="comparacio_L1C_L2A.csv")
    args = ap.parse_args()

    if args.input:
        part_a(args.input)
    part_b(args.l1c_base, args.l2a_base, args.radius, args.csv)


if __name__ == "__main__":
    main()
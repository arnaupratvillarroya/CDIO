"""
prepare.py - Extreu B02/B03/B04/B08 dels ZIP de Sentinel-2 i crea retalls 21x21
centrats en el pixel del ground truth.

Substitueix: procesar_diez_fechas, recortar_diez_fechas, recortar, recortar_ampliado.

Ús:
    python prepare.py --level L2A
    python prepare.py --level L1C
    python prepare.py --level L2A --out data/shadnagar_10_fechas   (reutilitzar carpeta antiga)
"""
import argparse
import glob
import os
import zipfile

import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

LAT, LON = 17.034261, 78.183078  # ground truth del target (Shadnagar)
BANDS = ["B02", "B03", "B04", "B08"]


def band_members(names, band, level):
    """Fitxers del ZIP que corresponen a una banda de 10 m."""
    if level == "L2A":
        return [n for n in names
                if "/IMG_DATA/R10m/" in n and n.endswith(f"_{band}_10m.jp2")]
    # L1C: els fitxers són directament a IMG_DATA/ (T43QHU_..._B02.jp2)
    return [n for n in names
            if "/IMG_DATA/" in n and n.endswith(f"_{band}.jp2")]


def crop(jp2_path, out_path, size):
    half = size // 2
    with rasterio.open(jp2_path) as src:
        x, y = transform("EPSG:4326", src.crs, [LON], [LAT])
        row, col = src.index(x[0], y[0])
        if not (0 <= row < src.height and 0 <= col < src.width):
            print("   Target fora de la imatge")
            return None
        window = Window(col - half, row - half, size, size)
        data = src.read(window=window)
        profile = src.profile.copy()
        profile.update(driver="GTiff", width=data.shape[2], height=data.shape[1],
                       transform=src.window_transform(window))
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data)
    return row, col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["L2A", "L1C"], default="L2A")
    ap.add_argument("--input", default=os.path.join(os.environ.get("USERPROFILE", os.path.expanduser("~")), "Downloads"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", type=int, default=21)
    args = ap.parse_args()

    out_base = args.out or f"data/shadnagar_{args.level}"
    os.makedirs(out_base, exist_ok=True)

    zips = sorted(glob.glob(os.path.join(args.input, f"S2*_MSI{args.level}_*.SAFE.zip")))
    print(f"ZIP {args.level} trobats: {len(zips)}")

    for zpath in zips:
        fname = os.path.basename(zpath)
        scene = f"{fname[:3]}_{fname[11:19]}"  # p.ex. S2A_20260310
        scene_folder = os.path.join(out_base, scene)
        crop_folder = os.path.join(scene_folder, "recorte_ampliado")
        os.makedirs(crop_folder, exist_ok=True)
        print("\nEscena:", scene)

        with zipfile.ZipFile(zpath) as z:
            for band in BANDS:
                members = band_members(z.namelist(), band, args.level)
                if not members:
                    print(f"  {band}: no trobada")
                    continue
                jp2 = z.extract(members[0], scene_folder)
                res = crop(jp2, os.path.join(crop_folder, band + ".tif"), args.size)
                if res:
                    print(f"  {band}: fila={res[0]}, columna={res[1]} -> recorte {args.size}x{args.size}")

    print("\nPreparació acabada.")


if __name__ == "__main__":
    main()
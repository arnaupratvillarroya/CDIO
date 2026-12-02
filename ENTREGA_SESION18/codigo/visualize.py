"""
visualize.py - Visualització dels retalls.

Substitueix: visualizar*, mapa_valores*, visualizar_rgb.

Ús:
    python visualize.py                                   (menú interactiu)
    python visualize.py --scene S2A_20260310 --band B04 --mode grid
    python visualize.py --scene 0 --mode rgb
    python visualize.py --scene 0 --band B04 --mode click   (show_geotiff de utils.py)
    python visualize.py --level L1C --mode all              (totes les escenes i bandes, amb clic)
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio

from utils import show_geotiff

BANDS = ["B02", "B03", "B04", "B08"]


def read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def show_grid(path, title):
    img = read(path)
    plt.figure(figsize=(10, 8))
    plt.imshow(img, cmap="gray", interpolation="nearest")
    plt.colorbar(label="Valor digital")
    plt.title(title)
    plt.xlabel("Columna")
    plt.ylabel("Fila")
    plt.xticks(np.arange(img.shape[1]))
    plt.yticks(np.arange(img.shape[0]))
    plt.grid(color="red", linewidth=0.4)
    plt.show()


def show_rgb(folder, title):
    chans = []
    for b in ["B04", "B03", "B02"]:
        ch = read(folder / f"{b}.tif").astype(float)
        lo, hi = np.percentile(ch, [2, 98])
        chans.append(np.clip((ch - lo) / (hi - lo), 0, 1))
    plt.figure(figsize=(8, 8))
    plt.imshow(np.dstack(chans), interpolation="nearest")
    plt.title(title + " - RGB")
    plt.axis("off")
    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["L2A", "L1C"], default="L2A")
    ap.add_argument("--base", default=None)
    ap.add_argument("--scene", default=None, help="nom o número d'escena")
    ap.add_argument("--band", default=None, choices=BANDS)
    ap.add_argument("--mode", choices=["grid", "rgb", "click", "all"], default="grid")
    ap.add_argument("--recal", action="store_true", help="usar la carpeta recalibrado/")
    args = ap.parse_args()

    base = Path(args.base or f"data/shadnagar_{args.level}")
    scenes = sorted(p.name for p in base.iterdir() if p.is_dir())
    sub = "recalibrado" if args.recal else "recorte_ampliado"

    if args.mode == "all":
        for s in scenes:
            for b in BANDS:
                show_geotiff(str(base / s / sub / f"{b}.tif"), title=f"{s} - {b}")
        return

    if args.scene is None:
        for i, s in enumerate(scenes):
            print(i, "-", s)
        args.scene = input("Escena (número): ")
    scene = scenes[int(args.scene)] if args.scene.isdigit() else args.scene
    folder = base / scene / sub

    if args.mode == "rgb":
        show_rgb(folder, scene)
        return

    band = (args.band or input("Banda (B02, B03, B04, B08): ").upper())
    path = folder / f"{band}.tif"
    if args.mode == "click":
        print(show_geotiff(str(path), title=f"{scene} - {band}"))
    else:
        show_grid(path, f"{scene} - {band}")


if __name__ == "__main__":
    main()
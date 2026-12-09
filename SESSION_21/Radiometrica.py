import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from calib_common import *

# ---- A EDITAR ----
PUNT = {"fosca": "G?", "clara": "G?"}      # punt GNSS (nom de punts_gnss.csv) de cada full
FOTO = {"fosca": BASE / "Data" / "foto_fosca.jpg",
        "clara": BASE / "Data" / "foto_clara.jpg"}
HALF_PX = 0            # 0 = només el píxel del full; 1 = mitjana 3x3
HALF_FOTO = 20         # finestra (±px) per promitjar el full a la foto
# ------------------

if any("?" in v for v in PUNT.values()):
    raise SystemExit("Edita PUNT amb els punts GNSS dels fulls")

punts = pd.read_csv(BASE / "punts_gnss.csv").set_index("nom")


def reflectancia_foto(path, nom):
    """Clic al full; retorna [R, G, B] = DN mitjà / valor màxim del format."""
    arr = np.array(Image.open(path))[..., :3]
    dmax = np.iinfo(arr.dtype).max            # 255 (JPEG/PNG 8 bit) o 65535 (16 bit)
    print(f"{nom}: {arr.dtype}, rang dinàmic 0..{dmax}")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(arr)
    ax.set_title(f"Clic al centre del full {nom}")
    plt.show(block=False)
    (cx, cy), = plt.ginput(1, timeout=0)
    plt.close(fig)
    cx, cy = int(cx), int(cy)
    roi = arr[cy - HALF_FOTO:cy + HALF_FOTO + 1, cx - HALF_FOTO:cx + HALF_FOTO + 1]
    return roi.reshape(-1, 3).mean(axis=0) / dmax


# 1) Descarrega L1C i L2A al voltant dels punts, ja amb la correcció dx, dy
geom = caixa(punts.lat.mean(), punts.lon.mean())
prod = {}
for tag, col in (("L1C", "sentinel-2-l1c"), ("L2A", "sentinel-2-l2a")):
    d = descarrega(cerca_item(col, geom), geom)
    h, w = d["bands"]["green"].shape
    d["transform"] = desplaca(d["transform"], d["crs"], w, h)
    prod[tag] = d

# 2) Valors als fulls: satèl·lit (L1C TOA, L2A BOA) i foto in situ (reflectància "terra")
rows, X, Y = [], {}, {}
for k in ("fosca", "clara"):
    lat, lon = punts.loc[PUNT[k], ["lat", "lon"]]
    rf = reflectancia_foto(FOTO[k], k)
    # La foto només té RGB: pel NIR se suposa full espectralment neutre (= mitjana RGB)
    ground = dict(red=rf[0], green=rf[1], blue=rf[2], nir=rf.mean())
    for b in BANDS:
        l1c = valor(prod["L1C"]["bands"][b], prod["L1C"]["transform"], prod["L1C"]["crs"], lat, lon, HALF_PX)
        l2a = valor(prod["L2A"]["bands"][b], prod["L2A"]["transform"], prod["L2A"]["crs"], lat, lon, HALF_PX)
        X[(k, b)], Y[(k, b)] = l1c, ground[b]
        rows.append(dict(full=k, banda=b, L1C_TOA=l1c, L2A_BOA=l2a, foto_terra=ground[b]))
tab = pd.DataFrame(rows)
print(tab.round(4).to_string(index=False))
tab.to_csv(BASE / "comparacio_radiometrica.csv", index=False)

# 3) Recta empírica per banda: rho_terra = a * rho_L1C + b
coef = {}
for b in BANDS:
    dx = X[("clara", b)] - X[("fosca", b)]
    a = (Y[("clara", b)] - Y[("fosca", b)]) / dx if abs(dx) > 1e-6 else np.nan
    if not (0.3 < a < 3):          # full clar i fosc no distingibles a 10 m -> recta mal condicionada
        print(f"AVÍS {b}: guany a={a:.2f} poc creïble; s'usa a=1 i només offset")
        a = 1.0
        bb = np.mean([Y[(k, b)] - X[(k, b)] for k in ("fosca", "clara")])
    else:
        bb = Y[("fosca", b)] - a * X[("fosca", b)]
    coef[b] = dict(a=float(a), b=float(bb))
    print(f"{b}: a={a:.3f}, b={bb:.3f}")

json.dump(coef, open(BASE / "calibracio_radiometrica.json", "w"), indent=2)
print("Guardat calibracio_radiometrica.json")

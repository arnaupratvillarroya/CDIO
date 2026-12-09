import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from calib_common import *

# Reutilitzem el mètode de les sessions 5-8 (processing/)
sys.path.insert(0, str(ROOT / "processing"))
from detect_waterbody import detect_waterbody
from coastline_estimator import detect_coastline

geom = llegeix_aoi()
coef = json.load(open(BASE / "calibracio_radiometrica.json"))

l2a = descarrega(cerca_item("sentinel-2-l2a", geom), geom)
l1c = descarrega(cerca_item("sentinel-2-l1c", geom), geom)

# L1C TOA -> reflectància de terra amb la recta empírica
l1c_cal = {b: np.clip(coef[b]["a"] * v + coef[b]["b"], 0, 1).astype("float32")
           for b, v in l1c["bands"].items()}

h, w = l2a["bands"]["green"].shape
tr_a = l2a["transform"]
tr_b = desplaca(tr_a, l2a["crs"], w, h)
h2, w2 = l1c_cal["green"].shape
tr_c = l1c["transform"]
tr_d = desplaca(tr_c, l1c["crs"], w2, h2)

VARIANTS = {
    "a) L2A":                   (l2a["bands"], tr_a),
    "b) L2A + dx,dy":           (l2a["bands"], tr_b),
    "c) L1C calibrada":         (l1c_cal, tr_c),
    "d) L1C calibrada + dx,dy": (l1c_cal, tr_d),
}


def costa(bands):
    g, n = bands["green"], bands["nir"]
    valid = np.isfinite(g) & np.isfinite(n) & ((g + n) != 0)
    ndwi = np.where(valid, (g - n) / np.where(valid, g + n, 1), -1.0)   # mateix NDWI que ndwi_denoising.py
    water = detect_waterbody(ndwi)
    coast = detect_coastline(water)
    # descarta la "costa" artificial a la vora de la imatge / zona sense dada
    coast &= binary_erosion(valid, structure=np.ones((3, 3)), border_value=0)
    return water, coast


res = {}
for k, (bands, tr) in VARIANTS.items():
    water, coast = costa(bands)
    r, c = np.nonzero(coast)
    xs, ys = rasterio.transform.xy(tr, r, c)
    res[k] = dict(pts=np.column_stack([xs, ys]), bands=bands, tr=tr, water=water.mean())
    print(f"{k}: {len(r)} píxels de costa | {100 * water.mean():.1f}% aigua")

# Distància de cada costa a la variant a) (m, en UTM)
tree = cKDTree(res["a) L2A"]["pts"])
print("\nDistància de cada costa a la costa de a):")
for k, v in res.items():
    d = tree.query(v["pts"])[0]
    print(f"{k}: mitjana={d.mean():.1f} m | mediana={np.median(d):.1f} m | p95={np.percentile(d, 95):.1f} m")


def rgb(bands):
    img = np.dstack([bands["red"], bands["green"], bands["blue"]])
    lo, hi = np.nanpercentile(img, (2, 98))
    return np.clip(np.nan_to_num((img - lo) / (hi - lo + 1e-9)), 0, 1)


# 1) Costa sobre cada imatge
fig, axs = plt.subplots(2, 2, figsize=(14, 12))
for ax, (k, v) in zip(axs.ravel(), res.items()):
    img = rgb(v["bands"])
    l, t = v["tr"] * (0, 0)
    r_, b_ = v["tr"] * (img.shape[1], img.shape[0])
    ax.imshow(img, extent=(l, r_, b_, t))
    ax.scatter(v["pts"][:, 0], v["pts"][:, 1], s=3, c="red")
    ax.set_title(k)
plt.tight_layout()
plt.savefig(BASE / "costa_sobre_imatge.png", dpi=150)

# 2) Les 4 costes en un mapa
fig, ax = plt.subplots(figsize=(10, 10))
for (k, v), col in zip(res.items(), ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
    ax.scatter(v["pts"][:, 0], v["pts"][:, 1], s=4, c=col, label=k)
ax.set_aspect("equal")
ax.legend(markerscale=3)
ax.set_title("Línies de costa estimades (UTM, m)")
plt.savefig(BASE / "costa_mapa.png", dpi=150)
plt.show()

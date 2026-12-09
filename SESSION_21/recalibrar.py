import rasterio, pandas as pd
from rasterio.transform import Affine
from pyproj import Transformer

BASE = r"C:\Users\Usuario\Desktop\CDIO\SESSION_21"
image_path = BASE + r"\Data\S2L2Ax10_T31TDF-4add25bb9-20261127_TCI.tif"
out_path   = BASE + r"\Data\S2L2A_TCI_corrected.tif"
csv_in     = BASE + r"\distancies_equip.csv"

USAR_MEDIANA = False       # True si hi ha outliers (és més robust que la mitjana)

df = pd.read_csv(csv_in)
DX = df.dx_m.median() if USAR_MEDIANA else df.dx_m.mean()
DY = df.dy_m.median() if USAR_MEDIANA else df.dy_m.mean()
print(f"Punts: {len(df)} | DX={DX:.2f} m, DY={DY:.2f} m (imatge - GNSS, UTM)")

with rasterio.open(image_path) as src:
    u2i = Transformer.from_crs("EPSG:25831", src.crs, always_xy=True)
    i2u = Transformer.from_crs(src.crs, "EPSG:25831", always_xy=True)

    cx, cy = src.transform * (src.width / 2, src.height / 2)
    xu, yu = i2u.transform(cx, cy)
    xc, yc = u2i.transform(xu - DX, yu - DY)
    sx, sy = xc - cx, yc - cy
    print(f"Desplaçament aplicat en {src.crs}: sx={sx:.3f}, sy={sy:.3f}")

    profile = src.profile
    profile.update(transform=Affine.translation(sx, sy) * src.transform)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(src.read())

print("Guardat:", out_path)
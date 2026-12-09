import rasterio, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from rasterio.windows import Window
from pyproj import Transformer

BASE = r"C:\Users\Usuario\Desktop\CDIO\SESSION_21"
USAR_CORREGIDA = False     # False = imatge original; True = comprovar la corregida
image_path = BASE + (r"\Data\S2L2A_TCI_corrected.tif" if USAR_CORREGIDA
                     else r"\Data\S2L2Ax10_T31TDF-4add25bb9-20261127_TCI.tif")
csv_punts = BASE + r"\punts_gnss.csv"
csv_out   = BASE + (r"\distancies_corregida.csv" if USAR_CORREGIDA else r"\distancies_equip.csv")

EXCLOURE = ["G3"]              # p. ex. ["G3"] per saltar-se punts poc fiables
CRS_M = "EPSG:25831"
HALF = 40                  # retall de ±40 píxels
N_CLICKS = 5               # clics per punt (Enter per acabar abans)

punts = pd.read_csv(csv_punts)
punts = punts[~punts["nom"].isin(EXCLOURE)]
rows = []

with rasterio.open(image_path) as src:
    print("Imatge:", image_path, "| CRS:", src.crs)
    w2i = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    w2u = Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
    i2u = Transformer.from_crs(src.crs, CRS_M, always_xy=True)

    for _, p in punts.iterrows():
        nom, lat, lon = p["nom"], p["lat"], p["lon"]
        xg_i, yg_i = w2i.transform(lon, lat)
        xg_u, yg_u = w2u.transform(lon, lat)
        rg, cg = src.index(xg_i, yg_i)

        r0, c0 = max(rg - HALF, 0), max(cg - HALF, 0)
        win = Window(c0, r0, 2*HALF + 1, 2*HALF + 1)
        rgb = src.read([1, 2, 3], window=win).transpose(1, 2, 0).astype(float)
        lo, hi = np.percentile(rgb, (2, 98), axis=(0, 1))
        rgb = np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1)

        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(rgb, interpolation="nearest",
                  extent=(c0-0.5, c0+win.width-0.5, r0+win.height-0.5, r0-0.5))
        ax.plot(cg, rg, "r+", ms=20, mew=2, label=f"GNSS {nom} ({p['metode']})")
        ax.legend()
        ax.set_title(f"{nom}: fins a {N_CLICKS} clics (clic dret = esborra, Enter = acabar)")
        plt.show(block=False)
        pts = plt.ginput(N_CLICKS, timeout=0, show_clicks=True)
        plt.close(fig)

        if not pts:
            print(f"{nom}: cap clic, s'omet.")
            continue

        pts = np.array(pts)
        cf, rf = pts[:, 0].mean(), pts[:, 1].mean()
        disp = pts.std(axis=0).mean() if len(pts) > 1 else np.nan

        x_i, y_i = src.transform * (cf + 0.5, rf + 0.5)
        xu, yu = i2u.transform(x_i, y_i)
        dx, dy = xu - xg_u, yu - yg_u

        rows.append(dict(punt=nom, metode=p["metode"], n_clics=len(pts),
                         dispersio_clic_px=disp, dx_m=dx, dy_m=dy,
                         dist_m=np.hypot(dx, dy),
                         x_gnss_utm=xg_u, y_gnss_utm=yg_u,
                         x_img_utm=xu, y_img_utm=yu))
        print(f"{nom}: {len(pts)} clics | dx={dx:.2f} dy={dy:.2f} m | disp={disp:.2f} px")

df = pd.DataFrame(rows)
df.to_csv(csv_out, index=False)

n = len(df)
print("\n=== RESUM ===")
print(f"Punts: {n}")
print(f"dx mitjà = {df.dx_m.mean():.2f} m (σ={df.dx_m.std():.2f}, EE={df.dx_m.std()/np.sqrt(n):.2f}) | mediana = {df.dx_m.median():.2f}")
print(f"dy mitjà = {df.dy_m.mean():.2f} m (σ={df.dy_m.std():.2f}, EE={df.dy_m.std()/np.sqrt(n):.2f}) | mediana = {df.dy_m.median():.2f}")
print(f"RMSE = {np.sqrt((df.dx_m**2 + df.dy_m**2).mean()):.2f} m")
print("Guardat:", csv_out)
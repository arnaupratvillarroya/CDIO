import glob, os
import pandas as pd
import rasterio
from pyproj import Transformer
from utils import show_geotiff   # adjust the import to where utils.py lives

# Ground truth (given lat/lon)
LAT, LON = 17.034261, 78.183078

files = sorted(glob.glob("Data/*.tif"))
rows = []

for f in files:
    with rasterio.open(f) as src:
        crs = src.crs
    # Ground truth in the file's CRS (so errors come out in meters)
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x_true, y_true = tr.transform(LON, LAT)

    name = os.path.basename(f)
    res = show_geotiff(f, title=name)      # click on the center
    if res is None:
        continue
    x_est, y_est, val = res

    dx, dy = x_est - x_true, y_est - y_true
    rows.append({"file": name, "x_est": x_est, "y_est": y_est,
                 "x_true": x_true, "y_true": y_true,
                 "dx": dx, "dy": dy, "err": (dx**2 + dy**2) ** 0.5})

df = pd.DataFrame(rows)
df.to_csv("clicks.csv", index=False)
print(df)
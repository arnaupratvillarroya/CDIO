import glob, os, re
import pandas as pd
import rasterio
from pyproj import Transformer
from utils import show_geotiff

LAT, LON = 17.034261, 78.183078
BAND_NAMES = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir"}

# Fill in: folder name -> satellite (look at the product name in the Search tab)
SATELLITE = {
    # "2025-01-07": "2B",
    # "2025-02-11": "2A",
    # "2025-03-05": "2C",
}

# Accepts .tif and .tiff, one level of date folders
files = sorted(glob.glob("Data/*/*.tif") + glob.glob("Data/*/*.tiff"))
files = [f for f in files if re.search(r"B0[2348]", os.path.basename(f))]
print(f"{len(files)} band files found")

OUT = "clicks.csv"
done = set(pd.read_csv(OUT)["file"]) if os.path.exists(OUT) else set()

for f in files:
    date = os.path.basename(os.path.dirname(f))
    band_id = re.search(r"B0[2348]", os.path.basename(f)).group()
    key = f"{date}/{os.path.basename(f)}"
    if key in done:
        continue                       # already clicked in a previous run

    with rasterio.open(f) as src:
        crs = src.crs
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x_true, y_true = tr.transform(LON, LAT)

    res = show_geotiff(f, title=f"{date}  {BAND_NAMES[band_id]} ({band_id})")
    if res is None:
        continue                       # window closed without clicking
    x_est, y_est, val = res
    dx, dy = x_est - x_true, y_est - y_true

    row = {"file": key, "date": date, "satellite": SATELLITE.get(date, "?"),
           "band": BAND_NAMES[band_id], "crs": str(crs),
           "x_est": x_est, "y_est": y_est, "x_true": x_true, "y_true": y_true,
           "dx": dx, "dy": dy, "err": (dx**2 + dy**2) ** 0.5}
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"{key}: dx={dx:.1f} m, dy={dy:.1f} m")
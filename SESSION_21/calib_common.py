import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.mask import mask
from rasterio.transform import Affine
from rasterio.warp import transform_geom

BASE = Path(r"C:\Users\Usuario\Desktop\CDIO\SESSION_21")
ROOT = BASE.parent                                   # arrel del repo (CDIO)
GEOJSON = ROOT / "data" / "Map_geojson" / "Castelldefels_map.geojson"
CSV_DIST = BASE / "distancies_equip.csv"             # dx, dy mesurats a comparar.py
USAR_MEDIANA = False                                 # mateix criteri que a recalibrar.py

DATE = "2026-11-27"
TILE = "31TDF"
STAC_URL = "https://earth-search.aws.element84.com/v1"
BANDS = ["red", "green", "blue", "nir"]
# Si l'asset no porta scale/offset als metadades STAC, s'usen aquests (baseline >= 04.00)
SCALE_DEF, OFFSET_DEF = 1e-4, -0.1


def llegeix_aoi():
    g = json.load(open(GEOJSON))
    if g.get("type") == "FeatureCollection":
        return g["features"][0]["geometry"]
    return g.get("geometry", g)


def caixa(lat0, lon0, d=0.003):
    """Polígon d'uns ±300 m al voltant d'un punt (GeoJSON, EPSG:4326)."""
    return {"type": "Polygon", "coordinates": [[
        [lon0 - d, lat0 - d], [lon0 + d, lat0 - d], [lon0 + d, lat0 + d],
        [lon0 - d, lat0 + d], [lon0 - d, lat0 - d]]]}


def cerca_item(collection, geometry):
    client = Client.open(STAC_URL)
    s = client.search(collections=[collection], intersects=geometry,
                      datetime=f"{DATE}T00:00:00Z/{DATE}T23:59:59Z")
    items = [i for i in s.items()
             if TILE in i.id or TILE in str(i.properties.get("grid:code", ""))]
    if not items:
        raise RuntimeError(f"Cap escena {collection} el {DATE} per a {TILE}")
    print(f"{collection}: {items[0].id}")
    return items[0]


def descarrega(item, geometry):
    """Retalla les bandes a la geometria i les converteix a reflectància (NaN = sense dada)."""
    out = {}
    for b in BANDS:
        rb = item.assets[b].extra_fields.get("raster:bands", [{}])[0]
        scale, offset = rb.get("scale", SCALE_DEF), rb.get("offset", OFFSET_DEF)
        with rasterio.open(item.assets[b].href) as src:
            geom = transform_geom("EPSG:4326", src.crs, geometry)
            dn, tr = mask(src, [geom], crop=True)
            crs = src.crs
        dn = dn[0].astype("float32")
        out[b] = np.where(dn == 0, np.nan, dn * scale + offset).astype("float32")
        print(f"  {b}: scale={scale}, offset={offset}")
    return dict(bands=out, transform=tr, crs=crs)


def dx_dy():
    df = pd.read_csv(CSV_DIST)
    return (df.dx_m.median(), df.dy_m.median()) if USAR_MEDIANA else (df.dx_m.mean(), df.dy_m.mean())


def desplaca(transform, crs, width, height):
    """Mateixa lògica que recalibrar.py: mou la imatge -(DX, DY) en UTM."""
    DX, DY = dx_dy()
    u2i = Transformer.from_crs("EPSG:25831", crs, always_xy=True)
    i2u = Transformer.from_crs(crs, "EPSG:25831", always_xy=True)
    cx, cy = transform * (width / 2, height / 2)
    xu, yu = i2u.transform(cx, cy)
    xc, yc = u2i.transform(xu - DX, yu - DY)
    return Affine.translation(xc - cx, yc - cy) * transform


def valor(rho, transform, crs, lat, lon, half=0):
    """Reflectància mitjana a la finestra (2*half+1)^2 al voltant del punt."""
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    c, r = ~transform * (x, y)
    r, c = int(np.floor(r)), int(np.floor(c))
    if not (half <= r < rho.shape[0] - half and half <= c < rho.shape[1] - half):
        raise ValueError("El punt cau fora de la imatge retallada")
    return float(np.nanmean(rho[r - half:r + half + 1, c - half:c + half + 1]))

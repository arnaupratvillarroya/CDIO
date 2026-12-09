
from pathlib import Path
import json
import rasterio
from rasterio.mask import mask
from rasterio.warp import transform_geom
from pystac_client import Client

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

GEOJSON_PATH = (
    PROJECT_DIR / "data" / "Map_geojson"
    / "Castelldefels_map.geojson"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "images_l1c_mt_1"

SCENE_ID = "S2B_31TDF_20261127_0_L1C"

COLLECTION = "sentinel-2-l1c"

REQUIRED_BANDS = ["blue", "green", "red", "nir"]

DATE_RANGE = (
    "2026-11-27T00:00:00Z/"
    "2026-11-27T23:59:59Z"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. READ AREA OF INTEREST
# ==========================================

if not GEOJSON_PATH.exists():
    raise FileNotFoundError(
        f"GeoJSON not found: {GEOJSON_PATH}"
    )

with open(GEOJSON_PATH, encoding="utf-8") as f:
    geojson = json.load(f)

if geojson["type"] == "FeatureCollection":
    aoi_geometry = geojson["features"][0]["geometry"]

elif geojson["type"] == "Feature":
    aoi_geometry = geojson["geometry"]

else:
    aoi_geometry = geojson


# ==========================================
# 3. SEARCH EXACT L1C SCENE
# ==========================================

print("Connecting to Earth Search...")

client = Client.open(
    "https://earth-search.aws.element84.com/v1"
)

search = client.search(
    collections=[COLLECTION],
    intersects=aoi_geometry,
    datetime=DATE_RANGE
)

items = list(search.items())

scene = next(
    (item for item in items if item.id == SCENE_ID),
    None
)

if scene is None:
    raise RuntimeError(
        f"Expected scene not found: {SCENE_ID}"
    )

print("\nScene selected:")
print("ID:", scene.id)
print("Date:", scene.datetime)
print(
    "Cloud cover:",
    scene.properties.get("eo:cloud_cover")
)


# ==========================================
# 4. CHECK REQUIRED ASSETS
# ==========================================

missing = [
    band for band in REQUIRED_BANDS
    if band not in scene.assets
]

if missing:
    raise ValueError(
        f"Missing Sentinel-2 assets: {missing}"
    )


# ==========================================
# 5. DOWNLOAD AND CROP EACH BAND
# ==========================================

print("\n========================================")
print("DOWNLOADING SENTINEL-2 L1C")
print("========================================")

for band in REQUIRED_BANDS:

    output_path = (
        OUTPUT_DIR / f"{SCENE_ID}_{band}.tif"
    )

    if output_path.exists():
        print(f"Already exists: {output_path.name}")
        continue

    asset_url = scene.assets[band].href

    print(f"\nDownloading {band.upper()}...")

    try:

        # Public Sentinel-2 data:
        # no AWS credentials are required.
        with rasterio.Env(AWS_NO_SIGN_REQUEST="YES"):

            with rasterio.open(asset_url) as src:

                if src.crs is None:
                    raise ValueError(
                        f"No CRS available for {band}"
                    )

                # Transform AOI to the raster CRS
                aoi_projected = transform_geom(
                    "EPSG:4326",
                    src.crs,
                    aoi_geometry
                )

                nodata = (
                    src.nodata
                    if src.nodata is not None
                    else 0
                )

                # Crop the image to the AOI
                crop, out_transform = mask(
                    src,
                    [aoi_projected],
                    crop=True,
                    nodata=nodata,
                    filled=True
                )

                # Copy the original raster profile
                profile = src.profile.copy()

                # Remove source-specific block settings
                for key in (
                    "blockxsize",
                    "blockysize",
                    "tiled",
                    "interleave",
                    "photometric"
                ):
                    profile.pop(key, None)

                profile.update(
                    driver="GTiff",
                    height=crop.shape[1],
                    width=crop.shape[2],
                    transform=out_transform,
                    count=1,
                    dtype=crop.dtype,
                    nodata=nodata,
                    compress="lzw"
                )

                # Save cropped band
                with rasterio.open(
                    output_path,
                    "w",
                    **profile
                ) as dst:

                    dst.write(crop[0], 1)

                    dst.update_tags(
                        scene_id=SCENE_ID,
                        band=band,
                        collection=COLLECTION
                    )

        print(f"Saved: {output_path}")

    except Exception as error:

        raise RuntimeError(
            f"Error downloading {band}: {error}"
        ) from error


# ==========================================
# 6. SUMMARY
# ==========================================

print("\n========================================")
print("L1C DOWNLOAD COMPLETED")
print("========================================")

for band in REQUIRED_BANDS:

    path = OUTPUT_DIR / f"{SCENE_ID}_{band}.tif"

    print(f"{band.upper()}: {path.exists()}")

print("\nOutput directory:", OUTPUT_DIR)

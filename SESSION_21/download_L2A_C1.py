
from pathlib import Path
import json
import csv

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
    PROJECT_DIR
    / "data"
    / "Map_geojson"
    / "Castelldefels_map.geojson"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "images_l2a_c1_mt_1"
)

STAC_URL = "https://earth-search.aws.element84.com/v1"

COLLECTION = "sentinel-2-c1-l2a"

SCENE_ID = "S2B_T31TDF_20261127T104907_L2A"

DATE_RANGE = (
    "2026-11-27T00:00:00Z/"
    "2026-11-27T23:59:59Z"
)

REQUIRED_BANDS = [
    "blue",
    "green",
    "red",
    "nir"
]

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. READ AREA OF INTEREST
# ==========================================

if not GEOJSON_PATH.exists():

    raise FileNotFoundError(
        f"GeoJSON not found: {GEOJSON_PATH}"
    )

with open(
    GEOJSON_PATH,
    encoding="utf-8"
) as file:

    geojson = json.load(file)

if geojson["type"] == "FeatureCollection":

    if not geojson.get("features"):
        raise ValueError("Empty GeoJSON.")

    aoi_geometry = geojson["features"][0]["geometry"]

elif geojson["type"] == "Feature":

    aoi_geometry = geojson["geometry"]

else:

    aoi_geometry = geojson


# ==========================================
# 3. CONNECT TO STAC
# ==========================================

print("Connecting to Earth Search...")

client = Client.open(STAC_URL)

print("Searching L2A Collection 1...")

search = client.search(
    collections=[COLLECTION],
    ids=[SCENE_ID],
    datetime=DATE_RANGE,
    intersects=aoi_geometry
)

items = list(search.items())

scene = next(
    (
        item for item in items
        if item.id == SCENE_ID
    ),
    None
)

if scene is None:

    raise RuntimeError(
        f"Scene not found: {SCENE_ID}"
    )


# ==========================================
# 4. DISPLAY SCENE INFORMATION
# ==========================================

print("\n========================================")
print("SELECTED L2A COLLECTION 1")
print("========================================")

print("ID:", scene.id)
print("Date:", scene.datetime)
print("Tile:", scene.properties.get("grid:code"))

print(
    "Processing baseline:",
    scene.properties.get("s2:processing_baseline")
)

print(
    "Cloud cover:",
    scene.properties.get("eo:cloud_cover")
)


# ==========================================
# 5. CHECK REQUIRED ASSETS
# ==========================================

missing = [
    band for band in REQUIRED_BANDS
    if band not in scene.assets
]

if missing:

    raise ValueError(
        f"Missing bands: {missing}"
    )


# ==========================================
# 6. DOWNLOAD AND CROP BANDS
# ==========================================

print("\n========================================")
print("DOWNLOADING L2A COLLECTION 1")
print("========================================")

metadata_rows = []

for band in REQUIRED_BANDS:

    print("\n----------------------------------------")
    print(f"PROCESSING {band.upper()}")
    print("----------------------------------------")

    asset = scene.assets[band]

    # Read radiometric metadata from STAC
    raster_bands = asset.extra_fields.get(
        "raster:bands",
        []
    )

    if len(raster_bands) != 1:

        raise ValueError(
            f"Unexpected raster metadata for {band}"
        )

    raster_metadata = raster_bands[0]

    scale = raster_metadata.get("scale")
    offset = raster_metadata.get("offset")
    nodata_metadata = raster_metadata.get("nodata")

    if scale is None or offset is None:

        raise ValueError(
            f"Missing scale/offset for {band}"
        )

    scale = float(scale)
    offset = float(offset)

    print("Asset URL:", asset.href)
    print("Scale:", scale)
    print("Offset:", offset)
    print("NoData:", nodata_metadata)

    output_path = (
        OUTPUT_DIR
        / f"{SCENE_ID}_{band}.tif"
    )

    # Do not silently overwrite previous results
    if output_path.exists():

        print(
            "File already exists:",
            output_path.name
        )

        with rasterio.open(output_path) as existing:

            if (
                existing.width <= 0
                or existing.height <= 0
            ):

                raise ValueError(
                    f"Existing file is invalid: {output_path}"
                )

        metadata_rows.append({
            "scene_id": SCENE_ID,
            "collection": COLLECTION,
            "band": band,
            "scale": scale,
            "offset": offset,
            "nodata": nodata_metadata,
            "output_file": str(output_path)
        })

        continue

    try:

        # Access public COG without AWS credentials
        with rasterio.Env(
            AWS_NO_SIGN_REQUEST="YES"
        ):

            with rasterio.open(asset.href) as src:

                if src.crs is None:

                    raise ValueError(
                        f"No CRS available for {band}"
                    )

                aoi_projected = transform_geom(
                    "EPSG:4326",
                    src.crs,
                    aoi_geometry
                )

                nodata = (
                    src.nodata
                    if src.nodata is not None
                    else nodata_metadata
                )

                if nodata is None:
                    nodata = 0

                crop, out_transform = mask(
                    src,
                    [aoi_projected],
                    crop=True,
                    nodata=nodata,
                    filled=True
                )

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

                with rasterio.open(
                    output_path,
                    "w",
                    **profile
                ) as dst:

                    # Preserve original digital numbers
                    dst.write(crop[0], 1)

                    # Store radiometric scale and offset
                    # as metadata, without changing pixel values.
                    dst.scales = (scale,)
                    dst.offsets = (offset,)

                    dst.update_tags(
                        scene_id=SCENE_ID,
                        collection=COLLECTION,
                        band=band,
                        stac_scale=str(scale),
                        stac_offset=str(offset),
                        radiometric_conversion=(
                            "reflectance = DN * scale + offset"
                        ),
                        pixel_values_modified="NO"
                    )

        print("Saved:", output_path)

        metadata_rows.append({
            "scene_id": SCENE_ID,
            "collection": COLLECTION,
            "band": band,
            "scale": scale,
            "offset": offset,
            "nodata": nodata_metadata,
            "output_file": str(output_path)
        })

    except Exception as error:

        raise RuntimeError(
            f"Error downloading {band}: {error}"
        ) from error


# ==========================================
# 7. SAVE BAND METADATA
# ==========================================

csv_path = (
    OUTPUT_DIR
    / "l2a_c1_band_metadata.csv"
)

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "scene_id",
        "collection",
        "band",
        "scale",
        "offset",
        "nodata",
        "output_file"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(metadata_rows)


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n========================================")
print("L2A COLLECTION 1 DOWNLOAD COMPLETED")
print("========================================")

for band in REQUIRED_BANDS:

    path = (
        OUTPUT_DIR
        / f"{SCENE_ID}_{band}.tif"
    )

    print(f"{band.upper()}: {path.exists()}")

print("\nMetadata saved:", csv_path)
print("\nOutput directory:", OUTPUT_DIR)

print(
    "\nOriginal pixel values have been preserved."
)

print(
    "Radiometric scale and offset are stored "
    "as GeoTIFF metadata."
)

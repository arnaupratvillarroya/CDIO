
from pathlib import Path
import json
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

STAC_URL = "https://earth-search.aws.element84.com/v1"

COLLECTION = "sentinel-2-l1c"

DATE_RANGE = (
    "2026-11-27T00:00:00Z/"
    "2026-11-27T23:59:59Z"
)

SCENE_ID = "S2B_31TDF_20261127_0_L1C"


# ==========================================
# 2. READ AREA OF INTEREST
# ==========================================

if not GEOJSON_PATH.exists():
    raise FileNotFoundError(
        f"GeoJSON not found: {GEOJSON_PATH}"
    )

with open(GEOJSON_PATH, encoding="utf-8") as file:
    geojson = json.load(file)

if geojson["type"] == "FeatureCollection":

    if not geojson.get("features"):
        raise ValueError("Empty GeoJSON FeatureCollection.")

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

print("Searching Sentinel-2 L1C...")

search = client.search(
    collections=[COLLECTION],
    intersects=aoi_geometry,
    datetime=DATE_RANGE
)

items = list(search.items())

print(f"\nScenes found: {len(items)}")


# ==========================================
# 4. SELECT THE EXPECTED SCENE
# ==========================================

scene = next(
    (item for item in items if item.id == SCENE_ID),
    None
)

if scene is None:

    print("\nExpected scene was not found.")

    print("\nAvailable scenes:")

    for item in items:
        print(item.id, item.datetime)

    raise RuntimeError(
        f"Expected scene not found: {SCENE_ID}"
    )


# ==========================================
# 5. DISPLAY SCENE INFORMATION
# ==========================================

print("\n========================================")
print("SELECTED SENTINEL-2 L1C SCENE")
print("========================================")

print("ID:", scene.id)
print("Date:", scene.datetime)
print("Platform:", scene.properties.get("platform"))
print("Cloud cover:", scene.properties.get("eo:cloud_cover"))


# ==========================================
# 6. DISPLAY TILE INFORMATION
# ==========================================

print("\nTile / grid properties:")

for key, value in scene.properties.items():

    if any(
        term in key.lower()
        for term in ["mgrs", "grid", "tile"]
    ):

        print(f"{key}: {value}")


# ==========================================
# 7. DISPLAY AVAILABLE BANDS
# ==========================================

print("\n========================================")
print("AVAILABLE ASSETS")
print("========================================")

for asset_name in sorted(scene.assets.keys()):

    asset = scene.assets[asset_name]

    print(f"\nAsset: {asset_name}")
    print("URL:", asset.href)
    print("Media type:", asset.media_type)
    print("Roles:", asset.roles)


# ==========================================
# 8. DISPLAY RADIOMETRIC METADATA ASSETS
# ==========================================

METADATA_ASSETS = [
    "product_metadata",
    "tileinfo_metadata",
    "granule_metadata"
]

print("\n========================================")
print("RADIOMETRIC METADATA")
print("========================================")

for metadata_name in METADATA_ASSETS:

    asset = scene.assets.get(metadata_name)

    if asset is None:

        print(f"\n{metadata_name}: NOT AVAILABLE")
        continue

    print(f"\n{metadata_name}")
    print("URL:", asset.href)
    print("Media type:", asset.media_type)
    print("Roles:", asset.roles)


# ==========================================
# 9. SUMMARY
# ==========================================

print("\n========================================")
print("L1C SEARCH COMPLETED")
print("========================================")

print("Selected scene:", scene.id)
print("Date:", scene.datetime)
print("Available assets:", len(scene.assets))

print("\nMetadata inspection completed.")

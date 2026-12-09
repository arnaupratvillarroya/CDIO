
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

OUTPUT_DIR = BASE_DIR / "Data" / "Metadata" / "L2A_C1"

STAC_URL = "https://earth-search.aws.element84.com/v1"

COLLECTION = "sentinel-2-c1-l2a"

DATE_RANGE = (
    "2026-11-27T00:00:00Z/"
    "2026-11-27T23:59:59Z"
)

TARGET_TILE = "31TDF"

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

print("\nCollection:", COLLECTION)
print("Target date:", DATE_RANGE)
print("Target tile:", TARGET_TILE)


# ==========================================
# 4. SEARCH WITH AREA OF INTEREST
# ==========================================

print("\nSearching with date and AOI...")

search = client.search(
    collections=[COLLECTION],
    datetime=DATE_RANGE,
    intersects=aoi_geometry,
    limit=100
)

items = list(search.items())

print(
    f"Scenes found with AOI: {len(items)}"
)


# ==========================================
# 5. IF EMPTY, SEARCH WITHOUT AOI
# ==========================================

if not items:

    print(
        "\nNo results with AOI. "
        "Trying date search without spatial filter..."
    )

    search = client.search(
        collections=[COLLECTION],
        datetime=DATE_RANGE,
        limit=100
    )

    items = list(search.items())

    print(
        f"Scenes found without AOI: {len(items)}"
    )


# ==========================================
# 6. INSPECT ALL SCENES
# ==========================================

results = []

matching_items = []

for index, item in enumerate(items, 1):

    properties = item.properties

    grid_code = properties.get(
        "grid:code"
    )

    zone = properties.get(
        "mgrs:utm_zone"
    )

    latitude_band = properties.get(
        "mgrs:latitude_band"
    )

    grid_square = properties.get(
        "mgrs:grid_square"
    )

    tile_id = properties.get(
        "s2:tile_id"
    )

    processing_baseline = properties.get(
        "s2:processing_baseline"
    )

    tile_matches = (
        grid_code == f"MGRS-{TARGET_TILE}"
        or (
            str(zone) == "31"
            and latitude_band == "T"
            and grid_square == "DF"
        )
        or (
            isinstance(tile_id, str)
            and "T31TDF" in tile_id
        )
        or TARGET_TILE in item.id
    )

    if tile_matches:
        matching_items.append(item)

    print("\n========================================")
    print(f"SCENE {index}")
    print("========================================")

    print("ID:", item.id)
    print("Date:", item.datetime)
    print("Grid:", grid_code)
    print("Tile ID:", tile_id)
    print("Processing baseline:", processing_baseline)
    print("Target tile match:", tile_matches)

    print(
        "Cloud cover:",
        properties.get("eo:cloud_cover")
    )

    print("Relevant properties:")

    for key, value in properties.items():

        if any(
            term in key.lower()
            for term in [
                "offset",
                "boa",
                "baseline",
                "processing"
            ]
        ):

            print(f"{key}: {value}")

    print("\nAvailable assets:")

    for asset_name, asset in item.assets.items():

        print(f"\n{asset_name}:")
        print("URL:", asset.href)

        raster_bands = asset.extra_fields.get(
            "raster:bands",
            []
        )

        if raster_bands:

            print(
                "Raster metadata:",
                raster_bands
            )

    results.append({
        "id": item.id,
        "datetime": str(item.datetime),
        "grid_code": grid_code,
        "tile_id": tile_id,
        "processing_baseline": processing_baseline,
        "target_tile_match": tile_matches,
        "cloud_cover": properties.get("eo:cloud_cover"),
        "properties": dict(properties),
        "assets": {
            name: {
                "href": asset.href,
                "extra_fields": dict(asset.extra_fields)
            }
            for name, asset in item.assets.items()
        }
    })


# ==========================================
# 7. SAVE SEARCH RESULTS
# ==========================================

output_json = (
    OUTPUT_DIR / "search_results.json"
)

with open(
    output_json,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4,
        default=str
    )


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n========================================")
print("L2A COLLECTION 1 SEARCH SUMMARY")
print("========================================")

print("Total scenes:", len(items))
print("Matching tile scenes:", len(matching_items))

for item in matching_items:

    print("\nMATCH:")
    print("ID:", item.id)
    print("Date:", item.datetime)
    print(
        "Baseline:",
        item.properties.get("s2:processing_baseline")
    )

print("\nSearch results saved:")
print(output_json)

if not matching_items:

    print(
        "\nThe target tile was not found "
        "in Collection 1 for this date."
    )

print("\nSearch completed.")

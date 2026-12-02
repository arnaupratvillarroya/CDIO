import glob, rasterio
f = sorted(glob.glob("Data/*/*.tif*"))[0]
print(f)
with rasterio.open(f) as src:
    print(src.crs, src.res, src.shape)
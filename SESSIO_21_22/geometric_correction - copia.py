
import rasterio
from affine import Affine

# Desplazamientos medios calculados con los 9 puntos
dx = -9.803
dy = 3.991

# Archivos de entrada y salida
input_file = "data/processed/EETAC_TCI_crop.tif"
output_file = "data/processed/EETAC_TCI_crop_corrected.tif"

# Abrimos la imagen original
with rasterio.open(input_file) as src:

    # Guardamos la información original
    profile = src.profile.copy()

    # Aplicamos el desplazamiento a la georreferenciación
    new_transform = Affine.translation(dx, dy) * src.transform

    # Actualizamos el perfil
    profile.update(transform=new_transform)

    # Creamos la imagen corregida
    with rasterio.open(output_file, "w", **profile) as dst:

        # Copiamos los datos de todos los canales
        dst.write(src.read())

print("Corrección geométrica aplicada correctamente.")
print(f"Imagen guardada en: {output_file}")
print(f"dx = {dx} m")
print(f"dy = {dy} m")

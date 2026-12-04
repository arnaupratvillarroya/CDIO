# utils_calibration.py

from rasterio.windows import Window
from pathlib import Path
import csv

import rasterio
import numpy as np
import matplotlib.pyplot as plt
from rasterio.transform import xy


# --------------------------------------------------
# CONFIGURACIÓN
# --------------------------------------------------

# Imagen generada por crop_eetac.py
INPUT_TIF = Path("data/processed/EETAC_TCI_crop.tif")

# Archivo donde guardaremos las coordenadas de los puntos.
OUTPUT_CSV = Path("data/processed/EETAC_points.csv")

# Número de puntos que queremos seleccionar.
POINTS_TO_SELECT = 9


# --------------------------------------------------
# VISUALIZACIÓN
# --------------------------------------------------

def stretch_band(band):
    """Normaliza una banda para visualizarla mejor."""

    band = band.astype(float)

    valid = np.isfinite(band)

    if not np.any(valid):
        return np.zeros(band.shape)

    p2, p98 = np.percentile(band[valid], [2, 98])

    if p98 == p2:
        return np.zeros(band.shape)

    result = (band - p2) / (p98 - p2)

    return np.clip(result, 0, 1)


# --------------------------------------------------
# SELECCIÓN DE PUNTOS
# --------------------------------------------------

def main():

    if not INPUT_TIF.exists():
        raise FileNotFoundError(
            f"No se encuentra el recorte: {INPUT_TIF.resolve()}\n"
            "Ejecuta primero crop_eetac.py."
        )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    points = []

    with rasterio.open(INPUT_TIF) as src:

        print(f"Imagen abierta: {INPUT_TIF}")
        print(f"Dimensiones: {src.width} x {src.height}")
        print(f"CRS: {src.crs}")
        print(f"Selecciona {POINTS_TO_SELECT} puntos.")

        # Leer la imagen para mostrarla.
        if src.count >= 3:

            bands = src.read([1, 2, 3])

            rgb = np.dstack([
                stretch_band(bands[0]),
                stretch_band(bands[1]),
                stretch_band(bands[2])
            ])

            display_image = rgb
            cmap = None

        else:

            band = src.read(1)
            display_image = stretch_band(band)
            cmap = "gray"

       
        fig, ax = plt.subplots(figsize=(12, 9))

        ax.imshow(display_image, cmap=cmap)
        ax.set_title(
            f"Selecciona {POINTS_TO_SELECT} puntos\n"
            "Clic izquierdo: añadir | Clic derecho: deshacer"
        )

        ax.set_xlabel("Columna (píxeles)")
        ax.set_ylabel("Fila (píxeles)")

        # Marcadores de los puntos seleccionados.
        markers, = ax.plot(
            [], [], "ro",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            linestyle="None"
        )

        # Etiquetas numéricas.
        labels = []

        # Líneas guía que siguen al ratón.
        vertical_line = ax.axvline(
            0, color="yellow", linewidth=0.8, alpha=0.8
        )
        horizontal_line = ax.axhline(
            0, color="yellow", linewidth=0.8, alpha=0.8
        )

        # Panel de zoom.
        zoom_ax = fig.add_axes([0.72, 0.72, 0.22, 0.22])
        zoom_ax.set_title("Zoom del cursor", fontsize=9)
        zoom_ax.set_xticks([])
        zoom_ax.set_yticks([])

        zoom_image = zoom_ax.imshow(
            display_image,
            cmap=cmap,
            interpolation="nearest"
        )

        zoom_marker, = zoom_ax.plot(
            [], [], "r+", markersize=12, markeredgewidth=2
        )

        zoom_ax.set_xlim(0, 20)
        zoom_ax.set_ylim(20, 0)

        def onclick(event):

            if event.inaxes != ax:
                return

            if event.button == 1:

                if len(points) >= POINTS_TO_SELECT:
                    return

                col = int(round(event.xdata))
                row = int(round(event.ydata))

                if not (0 <= col < src.width and 0 <= row < src.height):
                    return

                pixel_value = float(src.read(
                    1,
                    window=Window(col, row, 1, 1)
                )[0, 0])

                row_min = max(0, row - 1)
                row_max = min(src.height, row + 2)
                col_min = max(0, col - 1)
                col_max = min(src.width, col + 2)

                neighborhood = src.read(
                    1,
                    window=Window(
                        col_min,
                        row_min,
                        col_max - col_min,
                        row_max - row_min
                    )
                )

                mean_value = float(np.mean(neighborhood))

                map_x, map_y = xy(
                    src.transform,
                    row,
                    col,
                    offset="center"
                )

                point = {
                    "point": len(points) + 1,
                    "pixel_col": col,
                    "pixel_row": row,
                    "map_x": map_x,
                    "map_y": map_y,
                    "crs": str(src.crs),
                    "band1_value": pixel_value,
                    "band1_mean_3x3": mean_value
                }

                points.append(point)

            elif event.button == 3:

                if points:
                    points.pop()

            # Actualizar marcadores y numeración.
            markers.set_data(
                [p["pixel_col"] for p in points],
                [p["pixel_row"] for p in points]
            )

            for label in labels:
                label.remove()

            labels.clear()

            for p in points:
                label = ax.annotate(
                    str(p["point"]),
                    (p["pixel_col"], p["pixel_row"]),
                    xytext=(7, 7),
                    textcoords="offset points",
                    color="white",
                    fontsize=10,
                    fontweight="bold",
                    bbox=dict(
                        facecolor="red",
                        alpha=0.8,
                        edgecolor="white",
                        boxstyle="circle,pad=0.3"
                    )
                )
                labels.append(label)

            ax.set_title(
                f"Puntos seleccionados: "
                f"{len(points)}/{POINTS_TO_SELECT}"
            )

            fig.canvas.draw_idle()

            if len(points) == POINTS_TO_SELECT:
                print("¡Ya has seleccionado los 9 puntos!")
                plt.close(fig)

        def onmove(event):

            if event.inaxes != ax:
                vertical_line.set_visible(False)
                horizontal_line.set_visible(False)
                fig.canvas.draw_idle()
                return

            if event.xdata is None or event.ydata is None:
                return

            col = int(round(event.xdata))
            row = int(round(event.ydata))

            vertical_line.set_xdata([col, col])
            horizontal_line.set_ydata([row, row])

            vertical_line.set_visible(True)
            horizontal_line.set_visible(True)

            # Actualizar el zoom alrededor del cursor.
            half_zoom = 20

            zoom_ax.set_xlim(
                max(0, col - half_zoom),
                min(src.width, col + half_zoom)
            )

            zoom_ax.set_ylim(
                min(src.height, row + half_zoom),
                max(0, row - half_zoom)
            )

            zoom_marker.set_data([col], [row])

            fig.canvas.draw_idle()

        fig.canvas.mpl_connect("button_press_event", onclick)
        fig.canvas.mpl_connect("motion_notify_event", onmove)

        plt.show()

    # Guardar los puntos seleccionados.
    if points:

        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=points[0].keys()
            )

            writer.writeheader()
            writer.writerows(points)

        print(f"\nPuntos guardados en: {OUTPUT_CSV.resolve()}")
        print(f"Total de puntos guardados: {len(points)}")

    else:
        print("No se ha seleccionado ningún punto.")


if __name__ == "__main__":
    main()
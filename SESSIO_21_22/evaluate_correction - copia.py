
import numpy as np
import pandas as pd

# Desplazamientos originales de los 9 puntos
dx = np.array([
    -4.188,
    -10.284,
    -7.008,
    -4.948,
    -14.688,
    -8.110,
    -9.906,
    -18.270,
    -10.821
])

dy = np.array([
    -2.608,
    0.456,
    2.114,
    5.345,
    4.932,
    3.489,
    8.349,
    7.623,
    6.217
])

# Calcular desplazamientos medios
mean_dx = np.mean(dx)
mean_dy = np.mean(dy)

# Calcular errores residuales
dx_res = dx - mean_dx
dy_res = dy - mean_dy

# Error total de cada punto
error_res = np.sqrt(dx_res**2 + dy_res**2)

# Crear tabla de resultados
results = pd.DataFrame({
    "Punto": np.arange(1, 10),
    "dx_original (m)": dx,
    "dy_original (m)": dy,
    "dx_residual (m)": dx_res,
    "dy_residual (m)": dy_res,
    "Error residual (m)": error_res
})

print("\nRESULTADOS DE LA CORRECCIÓN GEOMÉTRICA")
print(results.round(3).to_string(index=False))

# RMSE antes y después
rmse_before = np.sqrt(np.mean(dx**2 + dy**2))
rmse_after = np.sqrt(np.mean(dx_res**2 + dy_res**2))

print("\nRESUMEN")
print(f"RMSE antes de corregir: {rmse_before:.3f} m")
print(f"RMSE después de corregir: {rmse_after:.3f} m")
print(f"Reducción del RMSE: {100*(1-rmse_after/rmse_before):.2f}%")

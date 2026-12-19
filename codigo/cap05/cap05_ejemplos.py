"""Capítulo 5 — Manipulación de datos temporales: listados del capítulo."""
from pathlib import Path
import numpy as np
import pandas as pd

# 5.4 Conversión y auditoría
raw = pd.DataFrame({
    "fecha": ["2026-01-04", "2026-01-01", "2026-01-02", "2026-01-02",
              "invalida", "2026-01-05"],
    "casos": [8, 4, 3, 2, 1, 0]})
raw["fecha"] = pd.to_datetime(raw["fecha"], errors="coerce")
rechazos = raw[raw.fecha.isna()]
validos = raw.dropna(subset=["fecha"])
diario = validos.groupby("fecha").casos.sum(min_count=1).sort_index()
calendario = pd.date_range(diario.index.min(), diario.index.max(), freq="D")
diario = diario.reindex(calendario)
diario.index.name = "fecha"
print(diario)
print("rechazos:", len(rechazos))

# 5.5 Cambio de frecuencia
semanal = pd.DataFrame({"total_parcial": diario.resample("W-SUN").sum(min_count=1),
                        "dias_validos": diario.resample("W-SUN").count()})
print(semanal)

# 5.7 Rezagos y ventanas como características
caracteristicas = pd.DataFrame({
    "objetivo": diario,
    "rezago1": diario.shift(1),
    "media2_prev": diario.shift(1).rolling(2).mean()})
print(caracteristicas)

# 5.8 Estandarización con estadísticos del entrenamiento
entrena, prueba = np.array([4., 5., 8.]), np.array([10.])
mu, sigma = entrena.mean(), entrena.std(ddof=0)
if sigma == 0:
    raise ValueError("Escala nula")
print(((prueba - mu) / sigma).round(4))

# Archivo de ejemplo reproducible
salida = Path(__file__).resolve().parents[2] / "datos" / "registros_sinteticos_cap05.csv"
raw.assign(fecha=raw.fecha.dt.strftime("%Y-%m-%d")).to_csv(salida, index=False)

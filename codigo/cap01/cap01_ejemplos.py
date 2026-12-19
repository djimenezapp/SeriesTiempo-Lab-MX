"""
Capítulo 1 — Introducción e historia de las series de tiempo.
Código de los listados del capítulo (ejecútalo por secciones desde codigo/cap01).
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

DATOS = Path(__file__).resolve().parents[2] / "datos"

# ------------------------------------------------------------------ 1.9.1
# Cálculo numérico desde cero (solo biblioteca estándar)
y = [10, 12, 15, 18, 20, 22, 25, 28]
entrena, prueba = y[:6], y[6:]
pronostico = [entrena[-1]] * len(prueba)            # ingenuo desde el origen T = 6
errores = [a - p for a, p in zip(prueba, pronostico)]
mae = sum(abs(e) for e in errores) / len(errores)
rmse = math.sqrt(sum(e * e for e in errores) / len(errores))
dif_entrena = [b - a for a, b in zip(entrena[:-1], entrena[1:])]
q = sum(abs(d) for d in dif_entrena) / len(dif_entrena)   # escala ingenua a un paso
mase = mae / q if q > 0 else float("nan")
print("errores:", errores, "| MAE:", mae, "| RMSE:", round(rmse, 4),
      "| q:", q, "| MASE:", mase)

# ------------------------------------------------------------------ 1.9.2
# Cargar una serie y declarar su índice temporal
metro = pd.read_csv(DATOS / "metro_afluencia_simulada.csv",
                    parse_dates=["fecha"], index_col="fecha")
assert metro.index.is_unique and metro.index.is_monotonic_increasing
metro = metro.asfreq("D")          # calendario diario completo
print(metro.head(4))
print("Observaciones:", len(metro), "| faltantes:", int(metro.isna().sum().iloc[0]))
print("Periodo:", metro.index.min().date(), "a", metro.index.max().date())

dias = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
por_dia = metro.groupby(metro.index.dayofweek)["afluencia_mill"].mean()
por_dia.index = dias
print(por_dia.round(2).to_dict())

# ------------------------------------------------------------------ 1.9.3
# Construcción de una serie mensual sintética con pandas
rng = np.random.default_rng(42)
t = np.arange(60)
fechas = pd.date_range("2021-01-01", periods=60, freq="MS")
tendencia = 40 + 0.45 * t
estacion = 8 * np.sin(2 * np.pi * t / 12)
ruido = rng.normal(0, 2, len(t))
s = pd.Series(tendencia + estacion + ruido, index=fechas, name="valor")
print(s.head(3).round(3))

# ------------------------------------------------------------------ 1.9.4
# Evaluación cronológica de dos referencias
tr, te = s.iloc[:-12], s.iloc[-12:]
ingenuo = np.repeat(tr.iloc[-1], len(te))
estacional = tr.iloc[-12:].to_numpy()
real = te.to_numpy()
for nombre, pron in [("Ingenuo", ingenuo), ("Ingenuo estacional", estacional)]:
    e = real - pron
    print(f"{nombre:19s} MAE={np.abs(e).mean():.2f}  RMSE={np.sqrt((e**2).mean()):.2f}")

# ------------------------------------------------------------------ 1.9.5
# Ruido blanco frente a caminata aleatoria
rng = np.random.default_rng(42)
eps = rng.normal(0, 1, 1000)
caminata = np.cumsum(eps)
for nombre, x in [("ruido blanco", eps), ("caminata", caminata)]:
    a, b = x[:500], x[500:]
    print(f"{nombre:13s} media 1a mitad={a.mean():6.2f}  2a mitad={b.mean():6.2f}"
          f"  var 1a={a.var():6.2f}  var 2a={b.var():6.2f}")

# ------------------------------------------------------------------ 1.9.6
# Tasas de crecimiento de un índice de precios
ipc = pd.read_csv(DATOS / "indice_precios_simulado.csv",
                  parse_dates=["fecha"], index_col="fecha").asfreq("MS")
ipc["infl_mensual_%"] = 100 * ipc["indice"].pct_change()
ipc["infl_anual_%"] = 100 * ipc["indice"].pct_change(12)
ipc["dlog_x100"] = 100 * np.log(ipc["indice"]).diff()
print(ipc.loc["2025-01":"2025-04"].round(3))

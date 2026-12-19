"""
Capítulo 1 — Generación de los conjuntos de datos SIMULADOS del libro.

Los datos imitan el comportamiento típico de fenómenos de la Ciudad de México
(afluencia del Metro, PM2.5, casos semanales de una enfermedad respiratoria y
un índice de precios), pero NO son datos oficiales. Se usan para que todos los
ejemplos sean reproducibles sin conexión a internet.

Uso:
    python generar_datos.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 2026
DATOS = Path(__file__).resolve().parents[2] / "datos"
DATOS.mkdir(exist_ok=True)
rng = np.random.default_rng(SEMILLA)


def metro_diario() -> pd.DataFrame:
    """Afluencia diaria (millones de pasajeros), 2 años: tendencia suave,
    estacionalidad semanal (fines de semana bajos), efecto de diciembre."""
    fechas = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    t = np.arange(len(fechas))
    tendencia = 3.10 + 0.00015 * t
    semanal = np.select([fechas.dayofweek == 5, fechas.dayofweek == 6],
                        [-0.75, -1.25], default=0.0)
    anual = -0.20 * np.isin(fechas.month, [12]) - 0.12 * np.isin(fechas.month, [4, 7])
    ruido = rng.normal(0, 0.08, len(fechas))
    y = tendencia + semanal + anual + ruido
    return pd.DataFrame({"fecha": fechas, "afluencia_mill": y.round(3)})


def pm25_diario() -> pd.DataFrame:
    """PM2.5 diario (µg/m³): estacionalidad anual (peor en la temporada
    seca fría) y ruido con persistencia AR(1)."""
    fechas = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    doy = fechas.dayofyear.values
    estacional = 24 + 9 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    e = np.zeros(len(fechas))
    choques = rng.normal(0, 4.0, len(fechas))
    for i in range(1, len(e)):
        e[i] = 0.7 * e[i - 1] + choques[i]
    y = np.clip(estacional + e, 3, None)
    return pd.DataFrame({"fecha": fechas, "pm25": y.round(1)})


def casos_semanales() -> pd.DataFrame:
    """Casos semanales de una enfermedad respiratoria: tres olas epidémicas."""
    fechas = pd.date_range("2021-01-03", periods=156, freq="W-SUN")
    t = np.arange(len(fechas))
    olas = (5200 * np.exp(-0.5 * ((t - 4) / 5) ** 2)
            + 7800 * np.exp(-0.5 * ((t - 32) / 4) ** 2)
            + 9500 * np.exp(-0.5 * ((t - 54) / 3) ** 2)
            + 2100 * np.exp(-0.5 * ((t - 82) / 5) ** 2)
            + 1300 * np.exp(-0.5 * ((t - 132) / 6) ** 2))
    base = 300
    y = rng.poisson(base + olas)
    return pd.DataFrame({"semana": fechas, "casos": y})


def indice_precios() -> pd.DataFrame:
    """Índice de precios mensual (base 100 en ene-2015) con crecimiento
    multiplicativo y estacionalidad leve."""
    fechas = pd.date_range("2015-01-01", "2025-12-01", freq="MS")
    t = np.arange(len(fechas))
    infl_mensual = 0.0035 + 0.0025 * np.exp(-0.5 * ((t - 90) / 10) ** 2)
    estac = 0.0015 * np.cos(2 * np.pi * (fechas.month.values - 1) / 12)
    choques = rng.normal(0, 0.0012, len(fechas))
    log_y = np.log(100) + np.cumsum(infl_mensual + estac + choques) - (infl_mensual[0] + estac[0] + choques[0])
    return pd.DataFrame({"fecha": fechas, "indice": np.exp(log_y).round(3)})


if __name__ == "__main__":
    metro_diario().to_csv(DATOS / "metro_afluencia_simulada.csv", index=False)
    pm25_diario().to_csv(DATOS / "pm25_simulado.csv", index=False)
    casos_semanales().to_csv(DATOS / "casos_respiratorios_simulados.csv", index=False)
    indice_precios().to_csv(DATOS / "indice_precios_simulado.csv", index=False)
    print("Datos simulados guardados en", DATOS)

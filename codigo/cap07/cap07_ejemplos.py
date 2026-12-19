"""Capítulo 7 — Componentes: descomposición clásica por medias móviles 2x12."""
import numpy as np
import pandas as pd

# 7.4.1 Media centrada 2x4 a mano
y4 = np.array([19, 26, 30, 25, 27, 34, 38, 33])
w4 = np.r_[.5, np.ones(3), .5] / 4
print("tendencia 2x4:", np.convolve(y4, w4, "valid"))   # t = 3, ..., 6

# 7.6 Implementación reproducible
rng = np.random.default_rng(7)
t = np.arange(72)
y = pd.Series(100 + .7 * t + 12 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 72),
              index=pd.date_range("2021-01-01", periods=72, freq="MS"))
m = 12
w = np.r_[.5, np.ones(m - 1), .5] / m                    # filtro 2x12
tendencia = np.full(len(y), np.nan)
tendencia[m // 2:-m // 2] = np.convolve(y, w, "valid")
d = y.to_numpy() - tendencia
perfil = np.array([np.nanmean(d[t % m == j]) for j in range(m)])
perfil -= perfil.mean()                                  # suma cero
estacion = perfil[t % m]
residuo = y - tendencia - estacion
print("perfil estacional:", perfil.round(2))
print("faltantes de tendencia:", int(np.isnan(tendencia).sum()))
print("desv. est. del residuo:", round(np.nanstd(residuo, ddof=1), 3))

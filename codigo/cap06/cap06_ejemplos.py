"""Capítulo 6 — Visualización: índices, cobertura y figura de pronóstico."""
import numpy as np
import pandas as pd

# 6.2 Índice base 100
A, B = np.array([100, 120, 90]), np.array([20, 24, 22])
print("A:", 100 * A / A[0], "B:", 100 * B / B[0])

# 6.5 Cobertura y amplitud
obs = np.array([10, 12, 15]); L = np.array([8, 10, 11]); U = np.array([11, 14, 14])
print("cobertura:", ((obs >= L) & (obs <= U)).mean().round(4), "| amplitud:", (U - L).mean().round(4))

# 6.6 Pronóstico estacional con corrección de sesgo y banda ilustrativa
rng = np.random.default_rng(42)
t = np.arange(60)
s = pd.Series(40 + .45 * t + 8 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 60),
              index=pd.date_range("2021-01-01", periods=60, freq="MS"))
hist, futuro = s.iloc[:-12], s.iloc[-12:]
err = hist.diff(12).dropna()
punto = hist.iloc[-12:].to_numpy() + err.mean()
sigma = err.std(ddof=1)
inf, sup = punto - 1.96 * sigma, punto + 1.96 * sigma
dentro = (futuro.to_numpy() >= inf) & (futuro.to_numpy() <= sup)
print("sesgo medio:", round(err.mean(), 3), "| sigma:", round(sigma, 3),
      "| cobertura:", f"{dentro.sum()}/{len(dentro)}")

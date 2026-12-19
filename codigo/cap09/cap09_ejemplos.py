"""Capítulo 9 — Box–Cox ajustado en entrenamiento e inversión."""
import numpy as np
from scipy import stats, special

rng = np.random.default_rng(9)
t = np.arange(72)
y = np.exp(3 + .025 * t + .15 * np.sin(2 * np.pi * t / 12) + rng.normal(0, .07, 72))
entrena, prueba = y[:60], y[60:]
z_entrena, lam = stats.boxcox(entrena)
z_prueba = special.boxcox(prueba, lam)
regreso = special.inv_boxcox(z_prueba, lam)
assert np.allclose(regreso, prueba)
print("lambda:", round(lam, 3))
mu, sd = entrena.mean(), entrena.std(ddof=0)
zp = (prueba - mu) / sd
print("puntuación Z de prueba (escala original):", round(zp.min(), 2), "a", round(zp.max(), 2))

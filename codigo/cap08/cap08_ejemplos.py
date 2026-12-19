"""Capítulo 8 — Regresión armónica frente al ingenuo estacional."""
import numpy as np

rng = np.random.default_rng(8)
t = np.arange(72)
y = 30 + .5 * t + 6 * np.sin(2 * np.pi * t / 12) + 3 * np.cos(2 * np.pi * t / 12) \
    + rng.normal(0, 1, 72)
X = np.column_stack([np.ones(len(t)), t,
                     np.sin(2 * np.pi * t / 12), np.cos(2 * np.pi * t / 12)])
beta = np.linalg.lstsq(X[:60], y[:60], rcond=None)[0]
pred = X[60:] @ beta
ingenuo = y[48:60]
print("coeficientes:", beta.round(3), "| amplitud:", round(np.hypot(beta[2], beta[3]), 3))
print("MAE regresión:", round(np.mean(abs(y[60:] - pred)), 3))
print("MAE ingenuo estacional:", round(np.mean(abs(y[60:] - ingenuo)), 3))

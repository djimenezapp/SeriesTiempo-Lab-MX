"""Capítulo 2 — Fundamentos matemáticos: listados del capítulo."""
import numpy as np

# 2.2 Diferencias
y = np.array([10, 12, 15, 18, 20, 22, 25, 28])
print("primera:", np.diff(y))
print("segunda:", np.diff(y, n=2))
print("estacional m=3:", y[3:] - y[:-3])

# 2.3 Retornos simples y logarítmicos
p = np.array([10, 12, 15])
r = p[1:] / p[:-1] - 1
g = np.diff(np.log(p))
print("r:", r, "| acumulado:", round(np.prod(1 + r) - 1, 4),
      "| suma g:", round(g.sum(), 4), "| ln(1.5):", round(np.log(1.5), 4))

# 2.6 Implementación en Python
t = np.arange(1, len(y) + 1)
X = np.column_stack((np.ones(len(t)), t))
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ beta
print(beta.round(4), round(res @ res, 4))
print(np.convolve(y, np.ones(3) / 3, "valid").round(4))
assert np.allclose(X.T @ res, 0)          # ortogonalidad de los residuos
print("pronóstico t=9:", round(beta[0] + beta[1] * 9, 4))

"""Capítulo 3 — Probabilidad y procesos estocásticos: listados del capítulo."""
import numpy as np

# 3.2 Ejemplo de conteos
valores, prob = np.array([0, 1, 2]), np.array([0.2, 0.5, 0.3])
media = valores @ prob
print("E[Y] =", round(media, 4), "| Var(Y) =", round(valores**2 @ prob - media**2, 4))

# 3.6.3 AR(1): pronósticos y varianza del error
c, phi, s2, yT = 2, 0.5, 1, 10
mu = c / (1 - phi)
print("mu =", mu, "| gamma0 =", round(s2 / (1 - phi**2), 4))
print("pronósticos:", [mu + phi**h * (yT - mu) for h in (1, 2, 3)],
      "| var error h=3:", sum(phi**(2 * j) for j in range(3)))

# 3.7 Simulación computacional
rng = np.random.default_rng(123)
n, paths, phi = 100, 400, .7
eps = rng.normal(0, 1, (paths, n))
rw = np.cumsum(eps, axis=1)
ar = np.zeros_like(eps)
ar[:, 0] = eps[:, 0] / np.sqrt(1 - phi**2)      # inicialización estacionaria
for t in range(1, n):
    ar[:, t] = phi * ar[:, t - 1] + eps[:, t]
print(round(rw[:, -1].var(), 2), round(ar[:, -1].var(), 2))

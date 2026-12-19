"""Capítulo 10 — Ruido dependiente sin correlación y varianza del error de una caminata."""
import numpy as np

rng = np.random.default_rng(10)
e = rng.normal(size=1801)
u = e[1:] * e[:-1]               # U_t = Z_t Z_{t-1}
rw = np.cumsum(e[1:])


def acf1(x):
    z = x - x.mean()
    return (z[1:] @ z[:-1]) / (z @ z)


print("ACF(1) de u:", round(acf1(u), 3), "| de u^2:", round(acf1(u * u), 3))
errores = rng.normal(size=(8000, 30)).cumsum(axis=1)
var = errores.var(axis=0)
print("varianza del error en h = 1, 10, 30:", var[[0, 9, 29]].round(2))

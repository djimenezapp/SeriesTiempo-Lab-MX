"""Capítulo 12 — ACF, PACF por Yule–Walker y Ljung–Box implementados a mano."""
import numpy as np
from scipy.linalg import toeplitz
from scipy.stats import chi2


def acf(y, K):
    z = np.asarray(y, dtype=float) - np.mean(y)
    return np.array([z[k:] @ z[:len(z) - k] / (z @ z) for k in range(K + 1)])


def pacf_yw(y, K):
    r = acf(y, K)
    return np.r_[1., [np.linalg.solve(toeplitz(r[:k]), r[1:k + 1])[-1] for k in range(1, K + 1)]]


def ljung_box(y, K, gl_usados=0):
    n = len(y)
    r = acf(y, K)[1:]
    Q = n * (n + 2) * np.sum(r * r / (n - np.arange(1, K + 1)))
    return Q, chi2.sf(Q, K - gl_usados)


if __name__ == "__main__":
    y = [10, 12, 15, 18, 20, 22, 25, 28]
    print("ACF:", acf(y, 2).round(6))
    print("PACF:", pacf_yw(y, 2).round(6))
    r1 = .7 / 1.49
    print("MA(1): rho1 =", round(r1, 4), "| phi22 =", round(-r1 ** 2 / (1 - r1 ** 2), 4))
    Q = 100 * 102 * (.04 / 99 + .01 / 98)
    print("Ljung-Box ejemplo: Q =", round(Q, 3), "p =", round(chi2.sf(Q, 2), 3))
    rng = np.random.default_rng(12)
    e = rng.normal(size=600)
    ar = np.zeros(600)
    for t in range(1, 600):
        ar[t] = .7 * ar[t - 1] + e[t]
    for nombre, x in [("AR(0.7)", ar), ("innovaciones", e)]:
        Q, p = ljung_box(x, 10)
        print(f"{nombre:13s} Q = {Q:7.2f}  p = {p:.3g}")

"""Capítulo 11 — ADF, KPSS y Phillips–Perron implementados con MCO y calibración Monte Carlo."""
import numpy as np


def mco(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    n, k = X.shape
    s2 = (u @ u) / (n - k)
    se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    return b, u, s2, se


def adf(y, p=2):
    d = np.diff(y)
    X = np.column_stack([np.ones(len(d) - p), y[p:-1]]
                        + [d[p - j:len(d) - j] for j in range(1, p + 1)])
    b, _, _, se = mco(X, d[p:])
    return b[1] / se[1]


def largo_plazo(u, L):
    n = len(u)
    return (u @ u + 2 * sum((1 - j / (L + 1)) * (u[j:] @ u[:-j]) for j in range(1, L + 1))) / n


def kpss(y, L=4):
    u = y - y.mean()
    return np.sum(np.cumsum(u) ** 2) / (len(y) ** 2 * largo_plazo(u, L))


def pp(y, L=4):
    X = np.column_stack([np.ones(len(y) - 1), y[:-1]])
    b, u, s2, se = mco(X, y[1:])
    n = len(u)
    g0, lr = u @ u / n, largo_plazo(u, L)
    return (np.sqrt(g0 / lr) * (b[1] - 1) / se[1]
            - .5 * (lr - g0) / np.sqrt(lr) * n * se[1] / np.sqrt(s2))


def ar1(n, phi, rng):
    x = np.zeros(n)
    x[0] = rng.normal() / np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    return x


if __name__ == "__main__":
    # Ejemplo de KPSS a mano
    u = np.array([1., -1, 2, -2])
    print("KPSS a mano:", np.sum(np.cumsum(u) ** 2) / (16 * largo_plazo(u, 0)))
    rng = np.random.default_rng(11)
    n, R = 120, 1500
    camin = [rng.normal(size=n).cumsum() for _ in range(R)]
    ruido = [rng.normal(size=n) for _ in range(R)]
    c_adf = np.percentile([adf(x) for x in camin], 5)
    c_pp = np.percentile([pp(x) for x in camin], 5)
    c_kpss = np.percentile([kpss(x) for x in ruido], 95)
    c_kpss_ar = np.percentile([kpss(ar1(n, .6, rng)) for _ in range(R)], 95)
    x_ar, x_rw = ar1(n, .6, rng), rng.normal(size=n).cumsum()
    print("críticos 5 %:  ADF", round(c_adf, 3), " KPSS", round(c_kpss, 3), " PP", round(c_pp, 3),
          " KPSS(AR 0.6)", round(c_kpss_ar, 3))
    for nombre, x in [("AR(0.6)", x_ar), ("Caminata", x_rw)]:
        print(f"{nombre:9s} ADF {adf(x):7.3f}  KPSS {kpss(x):6.3f}  PP {pp(x):7.3f}")

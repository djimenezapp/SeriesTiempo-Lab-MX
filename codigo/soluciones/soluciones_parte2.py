"""Solucionario de la Parte II (capítulos 7–12): ejercicios de programación.

Ejecutar:  python soluciones_parte2.py
Las pruebas del capítulo 11 se calculan con las funciones manuales del libro.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "cap11"))
from cap11_ejemplos import adf, kpss, pp          # noqa: E402

DATOS = RAIZ.parent / "datos"


def mae(e): return float(np.mean(np.abs(e)))


def acf(x, K):
    u = np.asarray(x, float) - np.mean(x)
    return np.array([u[k:] @ u[:len(u) - k] / (u @ u) for k in range(1, K + 1)])


def pacf(x, K):
    """PACF por Durbin–Levinson a partir de la ACF muestral."""
    r = np.r_[1.0, acf(x, K)]
    phi = np.zeros((K + 1, K + 1)); out = []
    phi[1, 1] = r[1]; out.append(r[1])
    for k in range(2, K + 1):
        num = r[k] - phi[k - 1, 1:k] @ r[1:k][::-1]
        den = 1 - phi[k - 1, 1:k] @ r[1:k]
        phi[k, k] = num / den
        phi[k, 1:k] = phi[k - 1, 1:k] - phi[k, k] * phi[k - 1, 1:k][::-1]
        out.append(phi[k, k])
    return np.array(out)


def filtro_centrado(y, m):
    w = np.ones(m) / m if m % 2 else np.r_[0.5, np.ones(m - 1), 0.5] / m
    return np.convolve(y, w, "valid"), len(w) // 2


# ------------------------------------------------------------------ cap. 7
def cap07():
    r = {}
    t = np.arange(24); T = 50 + t; S = 8 * np.sin(2 * np.pi * t / 12)
    est, k = filtro_centrado(T + S, 12)
    r["7.7"] = (len(est), float(np.max(np.abs(est - T[k:-k]))))
    t = np.arange(72)
    efecto = np.exp(3 + .025 * t) * (np.exp(.2 * np.sin(2 * np.pi * t / 12)) - 1)
    ciclo = lambda a: float(a.max() - a.min())
    r["7.8"] = (round(ciclo(efecto[:12]), 4), round(ciclo(efecto[-12:]), 4),
                round(ciclo(.2 * np.sin(2 * np.pi * t[:12] / 12)), 4))
    m = pd.read_csv(DATOS / "metro_afluencia_simulada.csv", parse_dates=["fecha"],
                    index_col="fecha").afluencia_mill.asfreq("D")
    tend, k = filtro_centrado(m.to_numpy(), 7)
    desv = m.to_numpy()[k:-k] - tend
    dias = m.index[k:-k].dayofweek
    perfil = pd.Series(desv).groupby(dias).mean()
    perfil -= perfil.mean()
    r["7.9"] = (len(m), len(tend), np.round(perfil.to_numpy(), 3).tolist())
    return r


# ------------------------------------------------------------------ cap. 8
def mensual8(n, semilla=8, amp=1.0):
    rng = np.random.default_rng(semilla)
    t = np.arange(n)
    est = 6 * np.sin(2 * np.pi * t / 12) + 3 * np.cos(2 * np.pi * t / 12) + 2 * np.sin(4 * np.pi * t / 12)
    return t, 30 + .5 * t + amp * est + rng.normal(0, 1, n), est


def armonicos(t, K):
    cols = [np.ones(len(t)), t]
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t / 12), np.cos(2 * np.pi * k * t / 12)]
    return np.column_stack(cols)


def cap08():
    r = {}
    t, y, _ = mensual8(48)
    D = np.column_stack([np.ones(48), t] + [(t % 12 == j).astype(float) for j in range(11)])
    b = np.linalg.lstsq(D[:36], y[:36], rcond=None)[0]
    r["8.7"] = (int(np.linalg.matrix_rank(D[:36])), D.shape[1], round(mae(y[36:] - D[36:] @ b), 4))
    t, y, est = mensual8(72)
    val = {}
    for K in (1, 2):
        X = armonicos(t, K)
        b = np.linalg.lstsq(X[:48], y[:48], rcond=None)[0]
        val[K] = round(mae(y[48:60] - X[48:60] @ b), 4)
    K = min(val, key=val.get)
    X = armonicos(t, K)
    b = np.linalg.lstsq(X[:60], y[:60], rcond=None)[0]
    prueba = mae(y[60:] - X[60:] @ b)
    y2 = y.copy(); y2[60:] += est[60:]                 # amplitud estacional duplicada
    r["8.8"] = (val, K, round(prueba, 4))
    r["8.9"] = round(mae(y2[60:] - X[60:] @ b), 4)
    return r


# ------------------------------------------------------------------ cap. 9
def cap09(semilla=109):
    r = {}
    rng = np.random.default_rng(semilla)
    t = np.arange(120)
    y = np.exp(3 + .01 * t + .15 * np.sin(2 * np.pi * t / 12) + rng.normal(0, .1, 120))
    tr, te = y[:96], y[96:]
    lo, hi = tr.min(), tr.max()
    glo, ghi = y.min(), y.max()
    r["9.7"] = (round(float(np.max((te - lo) / (hi - lo))), 4), round(float(np.max((te - glo) / (ghi - glo))), 4))
    z, lam = stats.boxcox(tr)
    from scipy.special import inv_boxcox
    err = np.max(np.abs(inv_boxcox(stats.boxcox(te, lam), lam) - te))
    r["9.8"] = (round(float(lam), 5), float(err))
    pm, pn = np.full(24, tr.mean()), np.full(24, tr[-1])
    r["9.9"] = (round(mae(te - pm), 4), round(mae(np.log(te) - np.log(pm)), 4),
                round(mae(te - pn), 4), round(mae(np.log(te) - np.log(pn)), 4))
    return r


# ------------------------------------------------------------------ cap. 10
def cap10(semilla=110):
    r = {}
    rng = np.random.default_rng(semilla)
    niv, dif = [], []
    for _ in range(500):
        a, b = rng.normal(size=(2, 120)).cumsum(axis=1)
        niv.append(np.corrcoef(a, b)[0, 1]); dif.append(np.corrcoef(np.diff(a), np.diff(b))[0, 1])
    r["10.7"] = (round(float(np.std(niv)), 4), round(float(np.std(dif)), 4))
    z = rng.normal(size=10001)
    u = z[1:] * z[:-1]
    r["10.8"] = (round(float(acf(u, 1)[0]), 4), round(float(acf(u ** 2, 1)[0]), 4))
    r["10.9"] = [round(1.96 * 3 * np.sqrt(h), 2) for h in (1, 4, 9, 16)]
    return r


# ------------------------------------------------------------------ cap. 11
def cap11(semilla=111, n=120):
    r = {}
    rng = np.random.default_rng(semilla)
    def ar(phi):
        e = rng.normal(size=n)
        x = np.zeros(n); x[0] = e[0]
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x
    critico = np.percentile([adf(rng.normal(size=n).cumsum()) for _ in range(600)], 5)
    tasas = {phi: 100 * np.mean([adf(ar(phi)) < critico for _ in range(500)]) for phi in (1.0, .99, .8)}
    r["11.8"] = (round(float(critico), 4), tasas)
    t = np.arange(n)
    x = np.zeros(n); e = rng.normal(size=n)
    for i in range(1, n):
        x[i] = .5 * x[i - 1] + e[i]
    y = 5 + .05 * t + x                                   # AR alrededor de una tendencia
    r["11.9"] = ([round(kpss(y, L), 4) for L in (0, 2, 4, 8, 12)],
                 [round(pp(y, L), 4) for L in (0, 2, 4, 8, 12)])
    # intercepto frente a intercepto con tendencia (residuos de la tendencia)
    X = np.column_stack([np.ones(n), t])
    u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r["11.10"] = {"c": (round(adf(y), 4), round(kpss(y, 4), 4), round(pp(y, 4), 4)),
                  "ct (sobre residuos)": (round(adf(u), 4), round(kpss(u, 4), 4), round(pp(u, 4), 4))}
    # cambio de nivel a la mitad
    z = np.zeros(n); e = rng.normal(size=n)
    for i in range(1, n):
        z[i] = .5 * z[i - 1] + e[i]
    w = z + 4 * (t >= n // 2)
    scr = lambda v: float(((v - v.mean()) ** 2).sum())
    scr_r, scr_u = scr(w), scr(w[:n // 2]) + scr(w[n // 2:])
    F = ((scr_r - scr_u) / 1) / (scr_u / (n - 2))
    r["11.11"] = (round(adf(w), 4), round(kpss(w, 4), 4), round(F, 2), round(adf(w - 4 * (t >= n // 2)), 4))
    return r


# ------------------------------------------------------------------ cap. 12
def cap12(semilla=112):
    r = {}
    rng = np.random.default_rng(semilla)
    e = rng.normal(size=1000)
    x = np.zeros(1000)
    for t in range(1, 1000):
        x[t] = -.7 * x[t - 1] + e[t]
    m = e + np.r_[0, -.7 * e[:-1]]
    x, m = x[200:], m[200:]
    r["12.7"] = (np.round(acf(x, 2), 4).tolist(), np.round(pacf(x, 2), 4).tolist(),
                 np.round(acf(m, 2), 4).tolist(), round(-.7 / 1.49, 4))
    u = rng.normal(size=200)
    r["12.8"] = (round(float(acf(u, 1)[0]), 4), round(float(acf(u + .1 * np.arange(200), 1)[0]), 4))
    d = np.diff(rng.normal(size=300).cumsum())
    r["12.9"] = (round(float(acf(d, 1)[0]), 4), round(float(pacf(d, 2)[1]), 4))
    return r


if __name__ == "__main__":
    for f in (cap07, cap08, cap09, cap10, cap11, cap12):
        for k, v in f().items():
            print(k, v)

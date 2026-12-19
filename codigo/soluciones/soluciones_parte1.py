"""Solucionario de la Parte I (capítulos 1–6): ejercicios de programación.

Ejecutar:  python soluciones_parte1.py
Imprime cada resultado numérico citado en el apéndice. Los datos son sintéticos.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATOS = Path(__file__).resolve().parents[2] / "datos"


def serie_mensual(amplitud=8.0, sd=2.0, semilla=42):
    """Serie del laboratorio del capítulo 1 (mismas innovaciones estandarizadas)."""
    rng = np.random.default_rng(semilla)
    t = np.arange(60)
    z = rng.normal(0, 1, 60)
    return 40 + 0.45 * t + amplitud * np.sin(2 * np.pi * t / 12) + sd * z


def mae(e): return float(np.mean(np.abs(e)))
def rmse(e): return float(np.sqrt(np.mean(np.square(e))))


# ------------------------------------------------------------------ cap. 1
def cap01():
    r = {}
    # 1.15 calendario con una fecha ausente
    fechas = pd.date_range("2025-01-01", periods=30, freq="D")
    s = pd.Series(np.arange(30, dtype=float), index=fechas).drop(fechas[10])
    s = s.reindex(fechas)
    r["1.15"] = (len(s), int(s.isna().sum()), int(s.notna().sum()))
    # 1.16 métricas del ejemplo de evaluación
    y = np.array([10, 12, 15, 18, 20, 22, 25, 28.])
    e = y[6:] - y[5]
    q = np.mean(np.abs(np.diff(y[:6])))
    r["1.16"] = (mae(e), round(rmse(e), 4), mae(e) / q)
    # 1.18 varianza entre 500 trayectorias de caminata
    rng = np.random.default_rng(118)
    Y = np.cumsum(rng.normal(0, 1, (500, 100)), axis=1)
    v = Y.var(axis=0, ddof=1); t = np.arange(1, 101)
    r["1.18"] = (round(v[19], 2), round(v[99], 2), round(float(np.max(np.abs(v / t - 1))), 3))
    # 1.19 cuatro escenarios de amplitud y ruido
    esc = {}
    for A in (4, 12):
        for sd in (1, 4):
            x = serie_mensual(A, sd)
            tr, te = x[:48], x[48:]
            esc[(A, sd)] = (round(mae(te - tr[-1]), 4), round(mae(te - tr[-12:]), 4))
    r["1.19"] = esc
    # 1.20 rezagos y diferencias
    df = pd.DataFrame({"y": serie_mensual()})
    for k in (1, 2, 12):
        df[f"rezago{k}"] = df.y.shift(k)
    df["dif"] = df.y.diff()
    r["1.20"] = df.isna().sum().to_dict()
    # 1.21 inflación anual frente a suma de diferencias logarítmicas
    p = pd.read_csv(DATOS / "indice_precios_simulado.csv", parse_dates=["fecha"], index_col="fecha").indice
    anual = np.log(p / p.shift(12))
    suma = np.log(p).diff().rolling(12).sum()
    simple = p / p.shift(12) - 1
    r["1.21"] = (float((anual - suma).abs().max()), round(float((simple - anual).abs().max()), 5))
    # 1.22 Metro con 3 % de filas eliminadas
    m = pd.read_csv(DATOS / "metro_afluencia_simulada.csv", parse_dates=["fecha"], index_col="fecha").afluencia_mill
    rng = np.random.default_rng(122)
    quitar = rng.choice(len(m), size=int(round(0.03 * len(m))), replace=False)
    incompleta = m.drop(m.index[quitar]).asfreq("D")
    hueco = incompleta.isna()
    interp = incompleta.interpolate()
    semanal = incompleta.fillna(incompleta.shift(7))
    r["1.22"] = (int(hueco.sum()), round(mae(interp[hueco] - m[hueco]), 4),
                 round(mae(semanal[hueco].dropna() - m[hueco][semanal[hueco].notna()]), 4),
                 int(semanal[hueco].isna().sum()))
    return r


# ------------------------------------------------------------------ cap. 2
def cap02():
    t = np.arange(1, 21)
    d2 = np.diff(t ** 2, n=2)
    y = np.array([10, 12, 15, 18, 20, 22, 25, 28.])
    tt = np.arange(1, 9)
    b1, b0 = np.polyfit(tt[:5], y[:5], 1)
    pron = b0 + b1 * tt[5:]
    e = y[5:] - pron
    # ventanas sobre la serie del capítulo 1
    x = serie_mensual()
    unif = np.convolve(x, np.ones(5) / 5, "valid")
    w = np.array([5, 4, 3, 2, 1]) / 15                 # del dato actual hacia atrás
    decr = np.array([w @ x[i - np.arange(5)] for i in range(4, 60)])
    return {"2.6": (len(d2), set(d2.tolist())),
            "2.7": (round(float(np.mean(np.abs(unif - x[4:]))), 3), round(float(np.mean(np.abs(decr - x[4:]))), 3),
                    float(np.arange(5) @ (np.ones(5) / 5)), round(float(np.arange(5) @ w), 3)),
            "2.8": (round(b0, 4), round(b1, 4), np.round(pron, 4).tolist(), np.round(e, 4).tolist(),
                    round(mae(e), 4), round(rmse(e), 4))}


# ------------------------------------------------------------------ cap. 3
def cap03(phi=0.7, R=1000, T=100, semilla=103):
    """Varianzas entre trayectorias (divisor R) para caminata, AR estacionario y AR desde cero."""
    rng = np.random.default_rng(semilla)
    eps = rng.standard_normal((R, T))
    inicial = rng.standard_normal(R) / np.sqrt(1 - phi ** 2)     # estado estacionario
    camino = np.cumsum(eps, axis=1)
    ar = np.empty((R, T)); cero = np.empty((R, T))
    previo, previo0 = inicial, np.zeros(R)
    for t in range(T):
        previo = phi * previo + eps[:, t]; ar[:, t] = previo
        previo0 = phi * previo0 + eps[:, t]; cero[:, t] = previo0
    v = lambda M, t: round(float(M[:, t - 1].var()), 4)
    return {"3.6": (v(camino, 20), v(camino, 100), v(ar, 20), v(ar, 100), round(1 / (1 - phi ** 2), 4)),
            "3.7": [round((-phi) ** k, 4) for k in (1, 2, 3)],
            "3.8": (v(cero, 1), v(ar, 1))}


# ------------------------------------------------------------------ cap. 4
def cap04():
    y = np.array([10, 12, 15, 18, 20, 22, 25, 28.])
    z = np.r_[y, 300]
    def rho1(x):
        u = x - x.mean(); return float(u[1:] @ u[:-1] / (u @ u))
    x = serie_mensual()
    retr3, retr12 = (3 - 1) / 2, (12 - 1) / 2
    return {"4.6": (y.mean(), np.median(y), round(y.var(ddof=1), 4), z.mean(), np.median(z), round(z.var(ddof=1), 2)),
            "4.7": (retr3, retr12),
            "4.8": (round(rho1(y), 4), round(rho1(np.diff(y)), 4), round(rho1(x), 4), round(rho1(np.diff(x)), 4))}


# ------------------------------------------------------------------ cap. 5
def cap05():
    s = pd.Series([4, np.nan, 8.])
    return {"5.8": (s.ffill().tolist(), s.interpolate().tolist())}


# ------------------------------------------------------------------ cap. 6
def cap06():
    rng = np.random.default_rng(42)
    t = np.arange(60)
    s = 40 + .45 * t + 8 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 60)
    hist, fut = s[:48], s[48:]
    err = hist[12:] - hist[:-12]
    punto = hist[-12:] + err.mean()
    sigma = err.std(ddof=1)
    L, U = punto - 1.96 * sigma, punto + 1.96 * sigma
    dentro = (fut >= L) & (fut <= U)
    a = 0.05
    score = (U - L) + 2 / a * (L - fut) * (fut < L) + 2 / a * (fut - U) * (fut > U)
    return {"6.8": (int(dentro.sum()), round(float(np.mean(U - L)), 4), round(float(score.mean()), 4))}


if __name__ == "__main__":
    for f in (cap01, cap02, cap03, cap04, cap05, cap06):
        for k, v in f().items():
            print(k, v)

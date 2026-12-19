"""Solucionario de los capítulos 19–24: ejercicios de programación.

Usa codigo/parte4/modelos_arima.py (simulación, ajuste CSS, pronóstico e
integración). Cada función imprime las cifras citadas en el apéndice.
"""
import sys
from itertools import product
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "parte4"))
sys.path.insert(0, str(RAIZ / "parte3"))
import modelos_arima as M                                    # noqa: E402
from metodos_clasicos import holt_winters                    # noqa: E402


def mae(e):
    return float(np.mean(np.abs(e)))


def mco_ar(x, p, T):
    """AR(p) con intercepto por MCO usando x[:T]; devuelve coeficientes."""
    X = np.column_stack([np.ones(T - p)] + [x[p - j:T - j] for j in range(1, p + 1)])
    return np.linalg.lstsq(X, x[p:T], rcond=None)[0]


def pron_ar(hist, b, h):
    hist = list(hist); out = []
    for _ in range(h):
        v = b[0] + sum(b[j] * hist[-j] for j in range(1, len(b)))
        hist.append(v); out.append(v)
    return np.array(out)


# ------------------------------------------------------------------ cap. 19
def cap19():
    r = {}
    med, frac = {}, {}
    for phi in (0.6, 0.95, 0.99):
        est = [mco_ar(M.simular_arma(120, 0.0, phi=(phi,), semilla=s), 1, 120)[1]
               for s in range(1900, 2100)]
        med[phi], frac[phi] = round(float(np.median(est)), 4), round(float(np.mean(np.array(est) >= 1)), 3)
    r["19.7"] = (med, frac)
    x = M.simular_arma(300, 20, phi=(0.65, -0.20), semilla=19)
    filas = {}
    for p in (1, 2, 3):
        b = mco_ar(x, p, 280)
        mod = np.abs(np.roots(np.r_[1.0, -b[1:]][::-1])).min()
        filas[p] = (round(mae(x[280:] - pron_ar(x[:280], b, 20)), 4), round(float(mod), 4))
    r["19.8"] = filas
    rng = np.random.default_rng(1913)
    phi, s = 0.65, 2.0
    eps = rng.normal(0, s, (3000, 12))
    err = np.zeros_like(eps)
    for h in range(12):
        err[:, h] = (phi ** np.arange(h, -1, -1) * eps[:, :h + 1]).sum(axis=1)
    banda = 1.96 * s * np.sqrt(np.cumsum(phi ** (2 * np.arange(12))))
    cob = np.mean(np.abs(err) <= banda, axis=0)
    r["19.9"] = (round(float(cob.mean()), 4), round(float(cob.min()), 4), round(float(cob.max()), 4))
    return r


# ------------------------------------------------------------------ cap. 20
def cap20():
    r = {}
    x = M.simular_arma(400, 0.0, theta=(0.4, 0.2), sigma=np.sqrt(2), semilla=2011)
    r["20.6"] = np.round(M.acf(x, 4)[1:], 4).tolist()
    th = [M.ajustar_css(M.simular_arma(300, 10, theta=(0.65,), semilla=s), (0, 1, 0, 0))["theta"][0]
          for s in range(2020, 2050)]
    r["20.7"] = (round(float(np.mean(th)), 4), round(float(np.min(th)), 4), round(float(np.max(th)), 4))
    x = M.simular_arma(300, 10, theta=(0.65,), semilla=20)[:280]
    e_ma = M.ajustar_css(x, (0, 1, 0, 0))["e"][M.B_INICIAL:]
    b = mco_ar(x, 1, 280)
    e_ar = (x[1:] - b[0] - b[1] * x[:-1])[M.B_INICIAL - 1:]
    r["20.8"] = {k: (round(float(M.acf(e, 1)[1]), 4), round(float(M.ljung_box(e, 12, 1)[1]), 4))
                 for k, e in (("MA(1)", e_ma), ("AR(1)", e_ar))}
    return r


# ------------------------------------------------------------------ cap. 21
def cap21():
    r = {}
    sd = {}
    for th in (-0.65, -0.60, 0.45):
        est = np.array([np.r_[a["phi"], a["theta"]] for a in
                        (M.ajustar_css(M.simular_arma(240, 0, phi=(0.65,), theta=(th,), semilla=s), (1, 1, 0, 0))
                         for s in range(2100, 2120))])
        sd[th] = (round(float(est[:, 0].std(ddof=1)), 4), round(float(est.sum(axis=1).std(ddof=1)), 4))
    r["21.5"] = sd
    A, C = M.polinomios((0.5,), (0.3,))
    p = M.psi(A, C, 21)
    r["21.6"] = (np.round(p[:4], 4).tolist(), float(p[20]))
    x = M.serie21()
    res = {}
    for nom, o in (("AR(1)", (1, 0, 0, 0)), ("MA(1)", (0, 1, 0, 0)), ("ARMA(1,1)", (1, 1, 0, 0))):
        e = [mae(x[t:t + 6] - M.pronosticar(x[:t], M.ajustar_css(x[:t], o), 6)) for t in range(300, 331, 6)]
        res[nom] = round(float(np.mean(e)), 4)
    r["21.7"] = res
    return r


# ------------------------------------------------------------------ cap. 22
def cap22():
    r = {}
    rng = np.random.default_rng(2211)
    t = np.arange(180); e = rng.normal(size=180)
    det, est = 10 + .25 * t + e, 10 + .25 * t + np.cumsum(e)
    X = np.column_stack([np.ones(180), t])
    res = lambda y: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r["22.6"] = {"recta": (round(float(M.acf(res(det), 1)[1]), 4), round(float(M.acf(res(est), 1)[1]), 4)),
                 "diferencia": (round(float(M.acf(np.diff(det), 1)[1]), 4), round(float(M.acf(np.diff(est), 1)[1]), 4))}
    inc = M.simular_arma(320, 0.35, phi=(0.5,), theta=(0.3,), semilla=22)
    y = 100 + np.r_[0.0, np.cumsum(inc)][:320]
    ea, ep = [], []
    for o in range(250, 301, 10):
        z = np.diff(y[:o])
        w = M.pronosticar(z, M.ajustar_css(z, (1, 1, 0, 0)), 10)
        ea.append(y[o:o + 10] - (y[o - 1] + np.cumsum(w))); ep.append(y[o:o + 10] - y[o - 1])
    r["22.7"] = (round(mae(np.concatenate(ea)), 4), round(mae(np.concatenate(ep)), 4))
    rng = np.random.default_rng(2213)
    err = np.cumsum(rng.normal(0, np.sqrt(3), (3000, 24)), axis=1)
    dentro = np.abs(err) <= 1.96 * np.sqrt(3 * np.arange(1, 25))
    r["22.8"] = (round(float(dentro.mean()), 4), round(float(dentro.all(axis=1).mean()), 4))
    return r


# ------------------------------------------------------------------ cap. 23
NOMBRES = {(0, 0, 0, 0): "Ruido blanco", (0, 1, 0, 0): "MA(1)", (1, 0, 0, 0): "AR(1)", (1, 1, 0, 0): "ARMA(1,1)"}


def cap23():
    r = {}
    x = M.serie21()
    tr, va = x[:300], x[300:330]
    pred = {o: M.pronosticar(tr, M.ajustar_css(tr, o), 30) for o in NOMBRES}
    r["23.6"] = {NOMBRES[o]: tuple(round(mae(va[:h] - p[:h]), 4) for h in (1, 6, 12)) for o, p in pred.items()}
    cand = {}
    for o in NOMBRES:
        aj = M.ajustar_css(tr, o)
        pv = M.ljung_box(aj["e"][M.B_INICIAL:], 12, sum(o))[1]
        cand[o] = (pv, mae(va[:12] - pred[o][:12]))
    ok = {o: v for o, v in cand.items() if v[0] >= .05}
    o = min(ok, key=lambda k: ok[k][1])
    p_test = M.pronosticar(x[:330], M.ajustar_css(x[:330], o), 30)
    r["23.7"] = (NOMBRES[o], round(cand[o][0], 4), round(cand[o][1], 4), round(mae(x[330:] - p_test), 4))
    prom = {}
    for o in NOMBRES:
        prom[o] = np.mean([mae(x[t:t + 6] - M.pronosticar(x[:t], M.ajustar_css(x[:t], o), 6))
                           for t in range(300, 325, 6)])
    g = min(prom, key=prom.get)
    p_test = M.pronosticar(x[:330], M.ajustar_css(x[:330], g), 30)
    r["23.8"] = ({NOMBRES[o]: round(float(v), 4) for o, v in prom.items()}, NOMBRES[g],
                 round(mae(x[330:] - p_test), 4))
    return r


# ------------------------------------------------------------------ cap. 24
def cap24():
    r = {}
    o24 = M.origenes24()                       # semilla 2411, 204 meses
    y, m = o24["y"], 12
    w = M.diferenciar(y, M.operador_diferencias(0, 1, m))
    r["24.6"] = np.round(M.acf(w, 24)[[1, 12, 24]], 4).tolist()
    G = M.operador_diferencias(0, 1, m)
    wd = M.diferenciar(y[:156], G)
    p_s = M.integrar(y[:156], M.pronosticar(wd, M.ajustar_css(wd, o24["orden"], m), 12), G)
    p_h = holt_winters(y[:156], 12, *o24["phw"], m=m)
    real = y[156:168]
    r["24.7"] = (M.texto_orden(o24["orden"]), o24["phw"], round(mae(real - p_s), 4), round(mae(real - p_h), 4),
                 round(mae(real - y[144:156]), 4))
    r["24.8"] = {k: round(v, 4) for k, v in o24["total"].items()}
    return r


if __name__ == "__main__":
    for f in (cap19, cap20, cap21, cap22, cap23, cap24):
        for k, v in f().items():
            print(k, v)

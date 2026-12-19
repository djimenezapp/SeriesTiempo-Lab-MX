"""Solucionario de la Parte III (capítulos 13–18): ejercicios de programación.

Usa las funciones de codigo/parte3/metodos_clasicos.py y el mismo protocolo:
meses 1–48 entrenamiento, 49–60 validación y 61–72 prueba.
"""
import sys
from itertools import product
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parte3"))
from metodos_clasicos import (serie, referencias, regresion, sma, ema, ses, holt,   # noqa: E402
                              holt_winters, elegir, H, cobertura_ses, mecanismos_hw)


def mae(e):
    return float(np.mean(np.abs(e)))



def acf(x, K):
    u = x - x.mean()
    return np.array([u[k:] @ u[:len(u) - k] / (u @ u) for k in range(1, K + 1)])


def serie_larga(n=108, semilla=314, tendencia=True):
    rng = np.random.default_rng(semilla)
    t = np.arange(n)
    return (80 + (0.55 * t if tendencia else 0) + 9 * np.sin(2 * np.pi * t / 12)
            + rng.normal(0, 2, n))


# ------------------------------------------------------------------ cap. 13
def cap13():
    r = {}
    rng = np.random.default_rng(1313)
    Y = 50 + rng.normal(0, 3, (500, 61))
    r["13.7"] = (round(mae(Y[:, 60] - Y[:, :60].mean(axis=1)), 4), round(mae(Y[:, 60] - Y[:, 59]), 4),
                 round(9 * (1 + 1 / 60), 3), 18)
    y = serie_larga(72, tendencia=False)
    p = referencias(y[:60], H)
    r["13.8"] = {k: round(mae(y[60:] - v), 4) for k, v in p.items()}
    y = serie()
    fijo = {k: mae(y[60:] - v) for k, v in referencias(y[:60], H).items()}
    un_paso = {k: mae(np.array([y[o] - referencias(y[:o], 1)[k][0] for o in range(60, 72)]))
               for k in ("Ingenuo", "Estacional")}
    r["13.9"] = {k: (round(fijo[k], 4), round(un_paso[k], 4)) for k in un_paso}
    return r


# ------------------------------------------------------------------ cap. 14
def cap14():
    r = {}
    rng = np.random.default_rng(1414)
    t = np.arange(72)
    e = rng.normal(0, 1, 72)
    z = 20 + .3 * t + 12 * (t >= 60) + e                       # salto no anticipado en la prueba
    Xr = np.column_stack([np.ones(72), t])
    br = np.linalg.lstsq(Xr[:60], z[:60], rcond=None)[0]
    r["14.6 salto en la prueba"] = (round(mae(z[60:] - Xr[60:] @ br), 4), round(mae(z[60:] - z[59]), 4))
    y = 20 + .3 * t + 6 * (t >= 40) + e                        # ruptura dentro del entrenamiento
    X1 = np.column_stack([np.ones(72), t]); X2 = np.column_stack([X1, (t >= 40)])
    p = {}
    for nombre, X in (("recta", X1), ("recta con escalón", X2)):
        b = np.linalg.lstsq(X[:60], y[:60], rcond=None)[0]
        p[nombre] = round(mae(y[60:] - X[60:] @ b), 4)
    r["14.6"] = p
    y = serie(); tt = np.arange(60)
    for nombre, est in (("recta", False), ("armónica", True)):
        cols = [np.ones(60), tt] + ([np.sin(2 * np.pi * tt / 12), np.cos(2 * np.pi * tt / 12)] if est else [])
        X = np.column_stack(cols)
        u = y[:60] - X @ np.linalg.lstsq(X, y[:60], rcond=None)[0]
        a = acf(u, 12)
        r[f"14.7 {nombre}"] = (round(a[0], 4), round(a[11], 4))
    def armo(x, h, K):
        def d(tt):
            c = [np.ones(len(tt)), tt]
            for k in range(1, K + 1):
                c += [np.sin(2 * np.pi * k * tt / 12), np.cos(2 * np.pi * k * tt / 12)]
            return np.column_stack(c)
        b = np.linalg.lstsq(d(np.arange(len(x))), x, rcond=None)[0]
        return d(np.arange(len(x), len(x) + h)) @ b
    val = {K: round(mae(y[48:60] - armo(y[:48], 12, K)), 4) for K in (1, 2)}
    K = min(val, key=val.get)
    r["14.8"] = (val, K, round(mae(y[60:] - armo(y[:60], 12, K)), 4))
    return r


# ------------------------------------------------------------------ cap. 15
def cap15():
    r = {}
    x = np.r_[np.zeros(20), np.full(20, 10.0)]
    def pasos(filtro):
        for k in range(1, 21):
            if filtro(x[:20 + k]) >= 9:
                return k
    r["15.7"] = {"SMA(3)": pasos(lambda z: z[-3:].mean()), "SMA(9)": pasos(lambda z: z[-9:].mean()),
                 "EMA(0.2)": pasos(lambda z: ema(z, 1, .2)[0])}
    y = serie(); rej = [(2,), (3,), (6,), (12,)]
    constante = lambda x, h, w: np.repeat(np.mean(x[-w:]), h)
    for nombre, f in (("recursivo", sma), ("constante", constante)):
        w = elegir(f, rej, y[:48], y[48:60])
        r[f"15.8 {nombre}"] = (w[0], round(mae(y[60:] - f(y[:60], H, *w)), 4))
    res = {}
    for h in (1, 12):                                   # MAE de la trayectoria de h pasos
        perd = {w: np.mean([np.mean(np.abs(y[o:o + h] - sma(y[:o], h, w))) for o in range(36, 49)])
                for w in (2, 3, 6, 12)}
        w = min(perd, key=perd.get); res[h] = (w, round(perd[w], 4))
    r["15.9"] = res
    return r


# ------------------------------------------------------------------ cap. 16
def cap16():
    r = {}
    rng = np.random.default_rng(1616)
    y = np.r_[np.full(36, 40.0), np.full(24, 50.0)] + rng.normal(0, 1, 60)
    out = {}
    for a in (.1, .4, .8):
        nivel, err = y[0], []
        for t in range(1, 60):
            if 36 <= t < 42:
                err.append(abs(y[t] - nivel))
            nivel += a * (y[t] - nivel)
        out[a] = round(float(np.mean(err)), 4)
    r["16.6"] = out
    y = serie()
    def sse(a):
        nivel, s = y[0], 0.0
        for v in y[1:48]:
            s += (v - nivel) ** 2; nivel += a * (v - nivel)
        return s
    rej = (.1, .2, .4, .6, .8, 1.)
    a_sse = min(rej, key=sse)
    a_val = elegir(ses, [(a,) for a in rej], y[:48], y[48:60])[0]
    r["16.7"] = (a_sse, a_val, round(mae(y[60:] - ses(y[:60], H, a_sse)), 4),
                 round(mae(y[60:] - ses(y[:60], H, a_val)), 4))
    por_h, media, conjunta = cobertura_ses()
    r["16.8"] = (round(100 * por_h.min(), 1), round(100 * por_h.max(), 1), round(100 * media, 2), round(100 * conjunta, 1))
    return r


# ------------------------------------------------------------------ cap. 17
def holt_recta(x, h, a, b, phi=1.0):
    """Holt con nivel inicial x[0] y pendiente de una recta ajustada a los seis primeros datos."""
    pendiente = np.polyfit(np.arange(6), x[:6], 1)[0]
    nivel = x[0]
    for valor in x[1:]:
        previo = nivel
        nivel = a * valor + (1 - a) * (nivel + phi * pendiente)
        pendiente = b * (nivel - previo) + (1 - b) * phi * pendiente
    return nivel + pendiente * np.cumsum(phi ** np.arange(1, h + 1))


def cap17():
    r = {}
    rng = np.random.default_rng(1717)
    t = np.arange(72)
    y = 30 + .8 * np.minimum(t, 52) + rng.normal(0, 1.2, 72)
    rej_lin = list(product((.2, .5, .8), (.1, .3, .6), (1.,)))
    rej = list(product((.2, .5, .8), (.1, .3, .6), (.9,)))
    for nombre, g in (("lineal", rej_lin), ("amortiguado", rej)):
        p = elegir(holt, g, y[:48], y[48:60])
        r[f"17.6 {nombre}"] = (p, round(mae(y[60:] - holt(y[:60], H, *p)), 4))
    y = serie()
    rej = list(product((.2, .5, .8), (.1, .3, .6), (1., .9)))
    for nombre, f in (("dos datos", holt), ("recta de seis", holt_recta)):
        p = elegir(f, rej, y[:48], y[48:60])
        r[f"17.7 {nombre}"] = (p, round(mae(y[60:] - f(y[:60], H, *p)), 4))
    y = serie_larga(108)
    p = elegir(holt, rej, y[:48], y[48:60])
    r["17.8"] = (p, {o: round(mae(y[o:o + 12] - holt(y[:o], 12, *p)), 4) for o in range(60, 97, 6)})
    return r


# ------------------------------------------------------------------ cap. 18
def cap18():
    r = {}
    rej = list(product((.2, .5, .8), (.1, .3), (.1, .3, .6)))
    rng = np.random.default_rng(1818)
    e = rng.normal(0, 1.5, 108)
    t = np.arange(108); s = np.sin(2 * np.pi * t / 12); base = 50 + .8 * t
    for gen, y in (("multiplicativo", base * (1 + .25 * s) + e), ("aditivo", base + 15 * s + e)):
        out = {}
        for tipo in ("aditivo", "multiplicativo"):
            f = lambda x, h, a, b, g, tp=tipo: holt_winters(x, h, a, b, g, tipo=tp)
            p = elegir(f, rej, y[:48], y[48:60])
            out[tipo] = (p, round(mae(y[60:72] - f(y[:60], 12, *p)), 4))
        r[f"18.6/18.7 generador {gen}"] = out
    _, res = mecanismos_hw()
    r["18.8"] = {k: round(v["agrupado"], 4) for k, v in res.items()}
    return r


if __name__ == "__main__":
    for f in (cap13, cap14, cap15, cap16, cap17, cap18):
        for k, v in f().items():
            print(k, v)

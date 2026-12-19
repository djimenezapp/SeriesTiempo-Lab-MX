"""Parte III — Métodos clásicos de pronóstico bajo un protocolo común.

Serie: y_t = 80 + 0.55 t + 9 sin(2 pi t / 12) + e_t,  e_t ~ N(0, 4),  t = 0..71 (semilla 13).
Meses 1–48: entrenamiento; 49–60: validación de hiperparámetros; 61–72: prueba (una sola vez).
Tras elegir hiperparámetros, cada método se reajusta con los meses 1–60 y pronostica 12 pasos.
"""
from itertools import product
import numpy as np

M, H = 12, 12


def serie(semilla=13):
    rng = np.random.default_rng(semilla)
    t = np.arange(72)
    return 80 + 0.55 * t + 9 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 72)


# ---------------------------------------------------------------- cap. 13
def referencias(x, h, m=M):
    x = np.asarray(x)
    return {"Media": np.repeat(x.mean(), h),
            "Ingenuo": np.repeat(x[-1], h),
            "Estacional": np.resize(x[-m:], h),
            "Deriva": x[-1] + np.arange(1, h + 1) * (x[-1] - x[0]) / (len(x) - 1)}


# ---------------------------------------------------------------- cap. 14
def regresion(x, h, estacional=False):
    def diseno(t):
        cols = [np.ones(len(t)), t]
        if estacional:
            cols += [np.sin(2 * np.pi * t / 12), np.cos(2 * np.pi * t / 12)]
        return np.column_stack(cols)
    X = diseno(np.arange(len(x)))
    b = np.linalg.lstsq(X, x, rcond=None)[0]
    return diseno(np.arange(len(x), len(x) + h)) @ b


# ---------------------------------------------------------------- cap. 15
def sma(x, h, w):
    historia = list(x)
    for _ in range(h):                       # convención recursiva
        historia.append(float(np.mean(historia[-w:])))
    return np.array(historia[-h:])


def ema(x, h, a):
    nivel = x[0]
    for valor in x[1:]:
        nivel = a * valor + (1 - a) * nivel
    return np.repeat(nivel, h)


# ---------------------------------------------------------------- cap. 16
def ses(x, h, a):
    nivel, errores = x[0], []
    for valor in x[1:]:
        errores.append(valor - nivel)
        nivel += a * (valor - nivel)         # corrección por el error
    return np.repeat(nivel, h)


# ---------------------------------------------------------------- cap. 17
def holt(x, h, a, b, phi=1.0):
    nivel, pendiente = x[0], x[1] - x[0]
    for valor in x[1:]:
        previo = nivel
        nivel = a * valor + (1 - a) * (nivel + phi * pendiente)
        pendiente = b * (nivel - previo) + (1 - b) * phi * pendiente
    return nivel + pendiente * np.cumsum(phi ** np.arange(1, h + 1))


# ---------------------------------------------------------------- cap. 18
def holt_winters(x, h, a, b, g, m=M, tipo="aditivo"):
    x = np.asarray(x, float)
    c1, c2 = x[:m].mean(), x[m:2 * m].mean()
    pendiente = (c2 - c1) / m
    nivel = c2 + (m - 1) / 2 * pendiente
    s = x[:m] - c1 if tipo == "aditivo" else x[:m] / c1
    s = s.copy()
    for j in range(2 * m, len(x)):
        i, previo, sp = j % m, nivel, s[j % m]
        if tipo == "aditivo":
            nivel = a * (x[j] - sp) + (1 - a) * (nivel + pendiente)
            pendiente = b * (nivel - previo) + (1 - b) * pendiente
            s[i] = g * (x[j] - nivel) + (1 - g) * sp
        else:
            nivel = a * (x[j] / sp) + (1 - a) * (nivel + pendiente)
            pendiente = b * (nivel - previo) + (1 - b) * pendiente
            s[i] = g * (x[j] / nivel) + (1 - g) * sp
    tendencia = nivel + np.arange(1, h + 1) * pendiente
    futuro = np.array([s[(len(x) + j) % m] for j in range(h)])
    if tipo == "aditivo":
        return tendencia + futuro
    if np.any(tendencia <= 0):
        raise ValueError("nivel futuro no positivo")
    return tendencia * futuro


# ---------------------------------------------------------------- utilidades
def mae(y, p): return float(np.mean(np.abs(y - p)))
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))


def mase(y, p, hist, m=M):
    escala = np.mean(np.abs(hist[m:] - hist[:-m]))
    return mae(y, p) / escala


def elegir(f, rejilla, entrena, valida):
    """Devuelve el hiperparámetro con menor MAE de validación (12 pasos desde el mes 48)."""
    errores = [(mae(valida, f(entrena, H, *p)), p) for p in rejilla]
    return min(errores, key=lambda e: e[0])[1]


def comparacion(semilla=13):
    y = serie(semilla)
    ent, val, hist, prueba = y[:48], y[48:60], y[:60], y[60:]
    pron, elegidos = {}, {}
    pron.update(referencias(hist, H))
    pron["Recta"] = regresion(hist, H)
    pron["Armónica"] = regresion(hist, H, True)
    w = elegir(sma, [(2,), (3,), (6,), (12,)], ent, val); elegidos["SMA w"] = w[0]
    pron["SMA"] = sma(hist, H, *w)
    a = elegir(ema, [(round(v, 1),) for v in np.arange(.1, .81, .1)], ent, val); elegidos["EMA alfa"] = a[0]
    pron["EMA"] = ema(hist, H, *a)
    a = elegir(ses, [(v,) for v in (.1, .2, .4, .6, .8, 1.)], ent, val); elegidos["SES alfa"] = a[0]
    pron["SES"] = ses(hist, H, *a)
    rej_lin = list(product((.2, .5, .8), (.1, .3, .6), (1.,)))
    rej = list(product((.2, .5, .8), (.1, .3, .6), (1., .9)))
    elegidos["Holt lineal"] = elegir(holt, rej_lin, ent, val)
    elegidos["Holt (con amortiguación)"] = p = elegir(holt, rej, ent, val)
    pron["Holt lineal"] = holt(hist, H, *elegidos["Holt lineal"])
    pron["Holt"] = holt(hist, H, *p)
    rej_hw = list(product((.2, .5, .8), (.1, .3), (.1, .3, .6)))
    for tipo, nombre in [("aditivo", "HW aditivo"), ("multiplicativo", "HW multiplicativo")]:
        f = lambda x, h, a, b, g, t=tipo: holt_winters(x, h, a, b, g, tipo=t)
        elegidos[nombre] = p = elegir(f, rej_hw, ent, val)
        pron[nombre] = f(hist, H, *p)
    tabla = {k: (mae(prueba, v), rmse(prueba, v), mase(prueba, v, hist)) for k, v in pron.items()}
    return y, pron, elegidos, tabla


if __name__ == "__main__":
    y, pron, elegidos, tabla = comparacion()
    print("Hiperparámetros elegidos en validación:")
    for k, v in elegidos.items():
        print(f"  {k:26s} {v}")
    print(f"{'Método':18s} {'MAE':>7s} {'RMSE':>7s} {'MASE':>7s}")
    for k, (a, r, s) in tabla.items():
        print(f"{k:18s} {a:7.3f} {r:7.3f} {s:7.3f}")

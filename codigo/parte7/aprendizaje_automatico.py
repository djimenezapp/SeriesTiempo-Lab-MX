"""Parte VII: machine learning para series de tiempo (capítulos 44–50).

Los capítulos 44–47 comparten la demanda diaria sintética de `demanda()` y la
misma matriz de características. Todo se evalúa con el mismo protocolo:
entrenamiento (objetivos 14–499), validación (500–649) y prueba (650–799);
pronóstico a un paso con los rezagos observados hasta cada fecha.

Ejecutar:  python aprendizaje_automatico.py      (imprime los resultados de los caps. 44–50)
"""
import itertools
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, IsolationForest)
from sklearn.metrics import precision_score, recall_score


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


# ================================================================ datos comunes 44–47
NOMBRES = ["lag1", "lag2", "lag7", "lag14", "media7", "DE7", "seno7", "coseno7", "evento"]


def demanda(n=800, semilla=44, salto=0.0, desde=650):
    """Demanda diaria: AR(1) alrededor de 25, ciclo semanal, evento cada 31 días y umbral en 29.

    `salto` suma una constante a la ecuación dinámica desde el índice `desde` (cap. 46).
    """
    rng = np.random.default_rng(semilla)
    t = np.arange(n)
    evento = (t % 31 == 0).astype(float)
    e = rng.normal(0, 1.6, n - 1)                    # una innovación por día después del primero
    y = np.empty(n); y[0] = 25.0
    for i in range(1, n):
        y[i] = (25 * (1 - 0.45) + 0.45 * y[i - 1] + 5 * np.sin(2 * np.pi * i / 7)
                + 4 * evento[i] + 3 * (y[i - 1] > 29) + salto * (i >= desde) + e[i - 1])
    return y, evento


def tabla_supervisada(y, evento):
    n = len(y)
    ix = np.arange(14, n)
    lags = y[ix[:, None] - np.array([1, 2, 7, 14])]
    prev = y[ix[:, None] - np.arange(1, 8)]          # sólo días anteriores
    X = np.column_stack([lags, prev.mean(axis=1), prev.std(axis=1),
                         np.sin(2 * np.pi * ix / 7), np.cos(2 * np.pi * ix / 7), evento[ix]])
    return ix, X, y[ix]


def particiones(ix):
    return ix < 500, (ix >= 500) & (ix < 650), ix >= 650


def datos():
    y, ev = demanda()
    ix, X, Y = tabla_supervisada(y, ev)
    tr, va, te = particiones(ix)
    ingenuo = y[ix - 7]                                # ingenuo semanal
    return dict(y=y, ev=ev, ix=ix, X=X, Y=Y, tr=tr, va=va, te=te, ingenuo=ingenuo)


def seleccionar(candidatos, d):
    """Elige por MAE de validación, reestima con entrenamiento + validación y califica en prueba."""
    X, Y, tr, va, te = d["X"], d["Y"], d["tr"], d["va"], d["te"]
    val = {}
    for nombre, modelo in candidatos:
        modelo.fit(X[tr], Y[tr]); val[nombre] = mae(Y[va], modelo.predict(X[va]))
    mejor = min(val, key=val.get)
    modelo = dict(candidatos)[mejor]
    modelo.fit(X[tr | va], Y[tr | va])
    p = modelo.predict(X[te])
    return dict(val=val, mejor=mejor, modelo=modelo, pred=p,
                mae=mae(Y[te], p), rmse=rmse(Y[te], p))


# ================================================================ cap. 44
def cap44():
    d = datos(); X, Y, tr, va, te = d["X"], d["Y"], d["tr"], d["va"], d["te"]
    filas = {}
    for nombre, cols in [("Ridge rezago 1", [0]), ("Ridge completo", list(range(9)))]:
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        m.fit(X[tr][:, cols], Y[tr]); v = mae(Y[va], m.predict(X[va][:, cols]))
        m.fit(X[tr | va][:, cols], Y[tr | va]); p = m.predict(X[te][:, cols])
        filas[nombre] = (v, mae(Y[te], p), rmse(Y[te], p), p)
    d.update(filas=filas, mae_ingenuo=mae(Y[te], d["ingenuo"][te]),
             rmse_ingenuo=rmse(Y[te], d["ingenuo"][te]))
    return d


# ================================================================ cap. 45
def cap45():
    d = datos()
    cand = [("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0)))]
    for C in (1, 10, 30):
        cand.append((f"SVR C={C}", make_pipeline(StandardScaler(),
                                                 SVR(C=C, epsilon=0.2, gamma="scale"))))
    r = seleccionar(cand, d)
    r["mae_ingenuo"] = mae(d["Y"][d["te"]], d["ingenuo"][d["te"]])
    return r


# ================================================================ cap. 46
def cap46():
    d = datos()
    cand = [(f"profundidad {p if p else 'sin límite'}",
             RandomForestRegressor(n_estimators=150, max_depth=p, min_samples_leaf=4,
                                   max_features=0.8, random_state=46, n_jobs=2))
            for p in (3, 6, None)]
    r = seleccionar(cand, d)
    r["importancias"] = dict(zip(NOMBRES, r["modelo"].feature_importances_))
    r["mae_ingenuo"] = mae(d["Y"][d["te"]], d["ingenuo"][d["te"]])
    return r


# ================================================================ cap. 47
def cap47(con_bibliotecas=True):
    d = datos()
    cand = [(f"GB profundidad {p}", GradientBoostingRegressor(
                n_estimators=120, max_depth=p, learning_rate=0.05,
                min_samples_leaf=5, random_state=47)) for p in (2, 3)]
    cand += [(f"HistGB hojas {h}", HistGradientBoostingRegressor(
                max_iter=120, max_leaf_nodes=h, learning_rate=0.05,
                min_samples_leaf=10, early_stopping=False, random_state=47)) for h in (7, 15)]
    if con_bibliotecas:
        try:
            from xgboost import XGBRegressor
            from lightgbm import LGBMRegressor
            cand += [("XGBoost profundidad 2", XGBRegressor(
                        n_estimators=120, max_depth=2, learning_rate=0.05,
                        objective="reg:squarederror", tree_method="hist",
                        random_state=47, n_jobs=2)),
                     ("LightGBM hojas 7", LGBMRegressor(
                        n_estimators=120, num_leaves=7, learning_rate=0.05,
                        min_child_samples=10, random_state=47, n_jobs=2, verbosity=-1))]
        except ImportError:
            pass
    r = seleccionar(cand, d)
    r["mae_ingenuo"] = mae(d["Y"][d["te"]], d["ingenuo"][d["te"]])
    return r


# ================================================================ cap. 48
def serie48(n=640, semilla=48):
    rng = np.random.default_rng(semilla)
    t = np.arange(n)
    evento = (t % 31 == 0).astype(float)
    g = 30 + 0.025 * t + 0.045 * np.maximum(t - 200, 0) - 0.035 * np.maximum(t - 350, 0)
    y = g + 3 * np.sin(2 * np.pi * t / 7) + 5 * evento + rng.normal(0, 1.5, n)
    return t, y, evento


def diseno48(t, nodos, evento, K=1):
    """Tiempo en centenas de días: así la penalización de las bisagras tiene escala útil."""
    u = t / 100
    cols = [np.ones(len(t)), u] + [np.maximum(u - k / 100, 0) for k in nodos]
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t / 7), np.cos(2 * np.pi * k * t / 7)]
    cols += [evento]
    return np.column_stack(cols)


def aditivo48(t, y, evento, fin, pen, K=1):
    """Regresión aditiva con bisagras cada 50 días dentro del entrenamiento [0, fin)."""
    nodos = np.arange(50, fin - 49, 50)
    A = diseno48(t, nodos, evento, K)
    reg = np.zeros(A.shape[1]); reg[2:2 + len(nodos)] = pen   # sólo bisagras
    b = np.linalg.solve(A[:fin].T @ A[:fin] + np.diag(reg), A[:fin].T @ y[:fin])
    return A @ b


def cap48(con_prophet=False):
    t, y, ev = serie48()
    val = {pen: mae(y[400:520], aditivo48(t, y, ev, 400, pen)[400:520]) for pen in (0.1, 1, 10)}
    pen = min(val, key=val.get)
    pred = aditivo48(t, y, ev, 520, pen)
    ingenuo = np.r_[y[513:520]] [np.arange(120) % 7]           # repite la última semana
    r = dict(t=t, y=y, ev=ev, val=val, pen=pen, pred=pred,
             mae=mae(y[520:], pred[520:]), rmse=rmse(y[520:], pred[520:]),
             mae_ingenuo=mae(y[520:], ingenuo))
    if con_prophet:
        r["prophet"] = prophet48(t, y, ev)
    return r


def prophet48(t, y, ev):
    import logging, pandas as pd
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    from prophet import Prophet
    df = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=len(t), freq="D"),
                       "y": y, "event": ev})
    def ajusta(fin, horizonte, cps):
        m = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False,
                    seasonality_mode="additive", changepoint_prior_scale=cps)
        m.add_regressor("event")
        m.fit(df.iloc[:fin])
        return m.predict(df.iloc[fin:fin + horizonte][["ds", "event"]]).yhat.to_numpy()
    val = {cps: mae(y[400:520], ajusta(400, 120, cps)) for cps in (0.01, 0.05, 0.5)}
    cps = min(val, key=val.get)
    p = ajusta(520, 120, cps)
    return dict(val=val, cps=cps, mae=mae(y[520:], p), rmse=rmse(y[520:], p))


# ================================================================ cap. 49
def dtw(a, b):
    D = np.full((len(a) + 1, len(b) + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(np.sqrt(D[-1, -1]))


def curvas49(semilla=49, por_grupo=8, L=32):
    """Familia 0: un pico (desplazado); familia 1: dos picos (desplazados)."""
    rng = np.random.default_rng(semilla)
    u = np.arange(L)
    curvas, grupo = [], []
    for g in (0, 1):
        for _ in range(por_grupo):
            c = rng.integers(10, 22)
            if g == 0:
                x = np.exp(-0.5 * ((u - c) / 3.0) ** 2)
            else:
                x = (np.exp(-0.5 * ((u - c + 7) / 2.0) ** 2) + np.exp(-0.5 * ((u - c - 7) / 2.0) ** 2))
            curvas.append(x + rng.normal(0, 0.08, L)); grupo.append(g)
    return np.array(curvas), np.array(grupo)


def cap49():
    X, g = curvas49()
    n = len(X)
    D = np.array([[dtw(X[i], X[j]) for j in range(n)] for i in range(n)])
    E = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    def medoides(M):
        mejor = None
        for par in itertools.combinations(range(n), 2):
            costo = M[:, par].min(axis=1).sum()
            if mejor is None or costo < mejor[0]:
                mejor = (costo, par)
        etiquetas = M[:, mejor[1]].argmin(axis=1)
        acierto = max(np.mean(etiquetas == g), np.mean(etiquetas != g))
        return mejor[0], mejor[1], etiquetas, acierto
    return dict(X=X, g=g, D=D, dtw=medoides(D), euclid=medoides(E))


# ================================================================ cap. 50
def serie50(n=500, semilla=50):
    """Señal horaria (periodo 24) con anomalías sólo después del índice 350."""
    rng = np.random.default_rng(semilla)
    t = np.arange(n)
    y = 20 + 5 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.8, n)
    verdad = np.zeros(n, bool)
    for k in (372, 401, 433, 466):                     # picos puntuales
        y[k] += 6; verdad[k] = True
    y[440:446] -= 4; verdad[440:446] = True            # anomalía colectiva (caída)
    return t, y, verdad


def cap50():
    t, y, verdad = serie50()
    idx = np.arange(24, len(y))
    r = y[idx] - y[idx - 24]                           # residuo estacional causal
    train, val, test = idx < 300, (idx >= 300) & (idx < 350), idx >= 350
    modelo = IsolationForest(random_state=50).fit(r[train, None])
    s = -modelo.score_samples(r[:, None])
    umbral_if = np.quantile(s[val], 0.98)
    a_if = s > umbral_if
    umbral_abs = np.quantile(np.abs(r[val]), 0.98)
    a_abs = np.abs(r) > umbral_abs
    def metricas(a):
        return (precision_score(verdad[idx[test]], a[test], zero_division=0),
                recall_score(verdad[idx[test]], a[test], zero_division=0), int(a[test].sum()))
    return dict(t=t, y=y, verdad=verdad, idx=idx, r=r, s=s, test=test,
                umbral_if=umbral_if, umbral_abs=umbral_abs, a_if=a_if, a_abs=a_abs,
                isolation=metricas(a_if), absoluto=metricas(a_abs))


if __name__ == "__main__":
    r = cap44()
    for k, (v, m, e, _) in r["filas"].items():
        print(f"Cap. 44  {k:16s} MAE val {v:.3f}  MAE prueba {m:.3f}  RMSE prueba {e:.3f}")
    print(f"         ingenuo semanal  MAE prueba {r['mae_ingenuo']:.3f}  RMSE {r['rmse_ingenuo']:.3f}")
    for cap, f in ((45, cap45), (46, cap46), (47, cap47)):
        r = f()
        print(f"Cap. {cap}  validación:", {k: round(v, 4) for k, v in r["val"].items()})
        print(f"         elegido {r['mejor']}: MAE prueba {r['mae']:.4f}  RMSE {r['rmse']:.4f}"
              f"  (ingenuo {r['mae_ingenuo']:.4f})")
    r = cap46(); print("Cap. 46  importancias:", {k: round(v, 3) for k, v in sorted(r["importancias"].items(), key=lambda z: -z[1])})
    r = cap48()
    print("Cap. 48  validación:", {k: round(v, 4) for k, v in r["val"].items()},
          f" elegido {r['pen']}: MAE {r['mae']:.4f} RMSE {r['rmse']:.4f}  ingenuo {r['mae_ingenuo']:.4f}")
    r = cap49()
    for k in ("dtw", "euclid"):
        c, par, _, acc = r[k]
        print(f"Cap. 49  {k:6s} costo {c:.4f}  medoides {par}  acierto {acc:.3f}")
    r = cap50()
    print("Cap. 50  Isolation Forest  precisión {:.3f}  sensibilidad {:.3f}  alarmas {}".format(*r["isolation"]),
          f" umbral {r['umbral_if']:.4f}")
    print("         |residuo|          precisión {:.3f}  sensibilidad {:.3f}  alarmas {}".format(*r["absoluto"]),
          f" umbral {r['umbral_abs']:.4f}")

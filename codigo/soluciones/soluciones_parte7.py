"""Solucionario de los capítulos 43–50: ejercicios de programación.

Usa codigo/parte6/procesamiento_senales.py (cap. 43) y
codigo/parte7/aprendizaje_automatico.py (caps. 44–50). Los tiempos de ejecución
son orientativos y dependen del equipo.
"""
import sys, time, itertools
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "parte6"))
sys.path.insert(0, str(RAIZ / "parte7"))
import procesamiento_senales as S                                    # noqa: E402
import aprendizaje_automatico as A                                    # noqa: E402
from sklearn.pipeline import make_pipeline                            # noqa: E402
from sklearn.preprocessing import StandardScaler                      # noqa: E402
from sklearn.linear_model import Ridge                                # noqa: E402
from sklearn.svm import SVR                                           # noqa: E402
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,   # noqa: E402
                              HistGradientBoostingRegressor, IsolationForest)
from sklearn.metrics import adjusted_rand_score                       # noqa: E402

r4 = lambda v: round(float(v), 4)
mae = A.mae


# ------------------------------------------------------------------ cap. 43
def senal43(rng, ini=400):
    s = np.r_[np.ones(128), 3 * np.ones(192), -np.ones(192)]
    s[ini:ini + 16] += 1.5
    return s, s + rng.normal(0, 0.7, 512)


def haar_umbral(x, J=5, factor=1.0):
    a, ds = S.haar(x, J)
    sigma = np.median(np.abs(ds[0] - np.median(ds[0]))) / 0.67449
    lam = factor * sigma * np.sqrt(2 * np.log(len(x)))
    return S.haar_inv(a, [np.sign(d) * np.maximum(np.abs(d) - lam, 0) for d in ds])


def cap43():
    r = {}
    out = {}
    for ini in (400, 403):
        s, x = senal43(np.random.default_rng(43), ini)
        z = haar_umbral(x)
        out[ini] = (r4(S.rmse(x - s)), r4(S.rmse(z - s)), r4(z[ini:ini + 16].mean() + 1))
    r["43.10"] = out
    s, x = senal43(np.random.default_rng(43))
    r["43.11"] = {J: (r4(S.rmse(haar_umbral(x, J) - s)), r4(haar_umbral(x, J)[400:416].mean() + 1))
                  for J in (2, 5)}
    det = {f: [] for f in (0, 0.5, 1, 1.5)}; err = {f: [] for f in det}; fa = {f: 0 for f in det}
    for sem in range(43130, 43180):
        s, x = senal43(np.random.default_rng(sem), 403)
        for f in det:
            z = haar_umbral(x, 5, f)
            det[f].append(z[403:419].mean() + 1 >= 0.75)
            fa[f] += int(z[352:368].mean() + 1 >= 0.75)          # bloque de control sin pulso
            err[f].append(S.rmse(z - s))
    r["43.12"] = {f: (round(float(np.mean(det[f])), 2), r4(np.mean(err[f])), fa[f]) for f in det}
    return r


# ------------------------------------------------------------------ cap. 44
def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def val_prueba(d, cols, X=None):
    X = d["X"] if X is None else X
    Y, tr, va, te = d["Y"], d["tr"], d["va"], d["te"]
    m = ridge().fit(X[tr][:, cols], Y[tr]); v = mae(Y[va], m.predict(X[va][:, cols]))
    m.fit(X[tr | va][:, cols], Y[tr | va])
    return v, mae(Y[te], m.predict(X[te][:, cols]))


def energias_haar(y, ix, L=32, J=5):
    out = []
    for t in ix:
        _, ds = S.haar(y[t - L:t], J)
        out.append([np.mean(d ** 2) for d in ds])
    return np.array(out)


def cap44():
    r = {}
    d = A.datos()
    todas = list(range(9))
    sin_cal = [0, 1, 2, 3, 4, 5]
    r["44.10"] = {k: tuple(r4(v) for v in val_prueba(d, c)) for k, c in (("completo", todas), ("sin calendario", sin_cal))}
    y = d["y"]; ok = d["ix"] >= 32
    E = energias_haar(y, d["ix"][ok])
    y2 = y.copy(); t0 = d["ix"][ok][100]; y2[t0:] += 50          # alterar el futuro no cambia la fila t0
    assert np.allclose(energias_haar(y2, [t0]), E[100:101])
    sub = {k: (v[ok] if isinstance(v, np.ndarray) and len(v) == len(d["ix"]) else v) for k, v in d.items()}
    Xh = np.column_stack([d["X"][ok], E])
    vb, _ = val_prueba(sub, todas)
    vh, _ = val_prueba(sub, list(range(14)), Xh)
    r["44.11"] = (r4(vb), r4(vh))
    h, dd = 3, 2
    r["44.12"] = {c: (c - h - dd, c - dd) for c in (500, 650)}
    return r


# ------------------------------------------------------------------ cap. 45
def cap45():
    r = {}
    d = A.datos(); X, Y, tr, va = d["X"], d["Y"], d["tr"], d["va"]
    mods = {"Ridge": ridge(),
            "SVR lineal": make_pipeline(StandardScaler(), SVR(kernel="linear", C=10, epsilon=0.2)),
            "SVR RBF": make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.2, gamma="scale"))}
    r["45.9"] = {k: r4(mae(Y[va], m.fit(X[tr], Y[tr]).predict(X[va]))) for k, m in mods.items()}
    out = {}
    for eps in (0.1, 0.2, 0.5, 1.0):
        m = make_pipeline(StandardScaler(), SVR(C=10, epsilon=eps, gamma="scale")).fit(X[tr], Y[tr])
        out[eps] = (len(m[-1].support_), r4(mae(Y[va], m.predict(X[va]))))
    r["45.10"] = out
    ix = d["ix"]; out = {}
    for C in (1, 10, 30):
        e = []
        for ini in (350, 400, 450, 500):
            fit = ix < ini; blq = (ix >= ini) & (ix < ini + 50)
            m = make_pipeline(StandardScaler(), SVR(C=C, epsilon=0.2, gamma="scale")).fit(X[fit], Y[fit])
            e.append(mae(Y[blq], m.predict(X[blq])))
        out[C] = r4(np.mean(e))
    r["45.11"] = out
    return r


# ------------------------------------------------------------------ cap. 46
def bosque(n=150):
    return RandomForestRegressor(n_estimators=n, max_depth=6, min_samples_leaf=4, max_features=0.8,
                                 random_state=46, n_jobs=1)


def cambio46(salto=8.0):
    """Entrena hasta 649 con parámetros congelados y predice a un paso con o sin salto desde 650."""
    res = {}
    for nombre, s in (("sin ruptura", 0.0), ("con ruptura", salto)):
        y, ev = A.demanda(salto=s)
        ix, X, Y = A.tabla_supervisada(y, ev)
        fit, te = ix < 650, ix >= 650
        pb = bosque().fit(X[fit], Y[fit]).predict(X[te])
        pr = ridge().fit(X[fit], Y[fit]).predict(X[te])
        res[nombre] = dict(bosque=mae(Y[te], pb), ridge=mae(Y[te], pr), media=float(Y[te].mean()),
                           max_bosque=float(pb.max()), max_hist=float(Y[fit].max()))
    return res


def cap46():
    r = {}
    d = A.datos(); X, Y, tr, va = d["X"], d["Y"], d["tr"], d["va"]
    out = {}
    for n in (150, 300):
        m = bosque(n); t0 = time.perf_counter(); m.fit(X[tr], Y[tr]); dt = time.perf_counter() - t0
        out[n] = (r4(mae(Y[va], m.predict(X[va]))), round(dt, 2))
    r["46.8"] = out
    cols = [0, 1, 4, 5, 6, 7, 8]                                 # sin rezagos 7 y 14
    m = bosque().fit(X[tr][:, cols], Y[tr])
    r["46.9"] = (out[150][0], r4(mae(Y[va], m.predict(X[va][:, cols]))))
    c = cambio46()
    r["46.10"] = {k: {kk: r4(vv) for kk, vv in v.items()} for k, v in c.items()}
    return r


# ------------------------------------------------------------------ cap. 47
def cap47():
    r = {}
    d = A.datos(); X, Y, tr, va = d["X"], d["Y"], d["tr"], d["va"]
    out = {}
    for eta in (0.03, 0.1):
        gb = GradientBoostingRegressor(n_estimators=120, max_depth=2, learning_rate=eta,
                                       min_samples_leaf=5, random_state=47).fit(X[tr], Y[tr])
        hg = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=7, learning_rate=eta,
                                           min_samples_leaf=10, early_stopping=False,
                                           random_state=47).fit(X[tr], Y[tr])
        out[eta] = (r4(mae(Y[va], gb.predict(X[va]))), r4(mae(Y[va], hg.predict(X[va]))))
    r["47.10"] = out
    # parada temprana con un bloque cronológico interno (últimos 100 objetivos del entrenamiento)
    fit = tr & (d["ix"] < 400); interno = tr & (d["ix"] >= 400)
    perd = []
    gb = GradientBoostingRegressor(n_estimators=600, max_depth=2, learning_rate=0.05,
                                   min_samples_leaf=5, random_state=47).fit(X[fit], Y[fit])
    for p in gb.staged_predict(X[interno]):
        perd.append(mae(Y[interno], p))
    best = int(np.argmin(perd)) + 1
    gb2 = GradientBoostingRegressor(n_estimators=best, max_depth=2, learning_rate=0.05,
                                    min_samples_leaf=5, random_state=47).fit(X[tr], Y[tr])
    versiones = {}
    try:
        import xgboost, lightgbm
        versiones = {"xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__}
    except ImportError:
        pass
    r["47.11"] = (best, r4(mae(Y[va], gb2.predict(X[va]))), versiones)
    tiempos = {}
    for n in (800, 1600, 3200):
        y, ev = A.demanda(n=n)
        ix, Xn, Yn = A.tabla_supervisada(y, ev)
        corte = int(0.6 * len(ix))
        reg = {}
        for nom, f in (("GB", lambda: GradientBoostingRegressor(n_estimators=60, max_depth=2, random_state=47)),
                       ("HistGB", lambda: HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=7,
                                                                        early_stopping=False, random_state=47))):
            ts = []
            for _ in range(3):
                t0 = time.perf_counter(); f().fit(Xn[:corte], Yn[:corte]); ts.append(time.perf_counter() - t0)
            reg[nom] = round(float(np.median(ts)), 3)
        tiempos[n] = (reg, int(Xn[:corte].nbytes + Yn[:corte].nbytes))
    r["47.12"] = tiempos
    return r


# ------------------------------------------------------------------ cap. 48
def ruptura48(pen=0.1, K=1):
    t, y, ev = A.serie48()
    y2 = y.copy(); y2[550:] += 8; y2[570] += 10             # salto y evento no anunciados
    p0 = A.aditivo48(t, y, ev, 520, pen, K)
    p1 = A.aditivo48(t, y2, ev, 520, pen, K)
    p2 = A.aditivo48(t, y2, ev, 580, pen, K)
    return dict(t=t, y=y, y2=y2, p1=p1, p2=p2, base=mae(y[520:], p0[520:]), con=mae(y2[520:], p1[520:]),
                congelado=mae(y2[580:], p1[580:]), reestimado=mae(y2[580:], p2[580:]))


def cap48():
    r = {}
    t, y, ev = A.serie48()
    val = {(K, pen): mae(y[400:520], A.aditivo48(t, y, ev, 400, pen, K)[400:520])
           for K in (1, 2, 3) for pen in (0.1, 1, 10)}
    mejor = {K: min(((pen, v) for (k, pen), v in val.items() if k == K), key=lambda z: z[1]) for K in (1, 2, 3)}
    K, (pen, _) = min(mejor.items(), key=lambda z: z[1][1])
    p = A.aditivo48(t, y, ev, 520, pen, K)
    r["48.9"] = ({k: (v[0], r4(v[1])) for k, v in mejor.items()}, (K, pen), r4(mae(y[520:], p[520:])))
    try:
        pr = A.prophet48(t, y, ev)
        r["48.10"] = (pr["cps"], r4(pr["mae"]))
    except ImportError:
        r["48.10"] = "Prophet no instalado"
    rp = ruptura48(pen, K)
    r["48.11"] = {k: r4(rp[k]) for k in ("base", "con", "congelado", "reestimado")}
    return r


# ------------------------------------------------------------------ cap. 49
def curvas(semilla, por_grupo=6, escala=False):
    X, g = A.curvas49(semilla, por_grupo)
    if escala:                                                  # nivel y amplitud ajenos a la familia
        rng = np.random.default_rng(semilla + 1000)
        X = rng.uniform(0.5, 3.0, (len(X), 1)) * X + rng.uniform(-2, 2, (len(X), 1))
    return X, g


def dtw_banda(a, b, w=None):
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = (1, m) if w is None else (max(1, i - w), min(m, i + w))
        for j in range(lo, hi + 1):
            D[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(np.sqrt(D[n, m]))


def matriz(X, Y, dist):
    return np.array([[dist(a, b) for b in Y] for a in X])


DIST = {"euclidiana": lambda a, b: float(np.sqrt(np.sum((a - b) ** 2))),
        "DTW": lambda a, b: dtw_banda(a, b), "banda 3": lambda a, b: dtw_banda(a, b, 3)}


def medoides(M, k=2):
    n = len(M)
    costo, par = min((M[:, list(p)].min(axis=1).sum(), p) for p in itertools.combinations(range(n), k))
    return costo, par, M[:, list(par)].argmin(axis=1)


def znorm(X):
    return (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)


def cap49():
    r = {}
    out = {}
    for sem in (49, 50, 51):
        X, g = curvas(sem)
        res = {}
        for k, f in DIST.items():
            c, _, et = medoides(matriz(X, X, f))
            res[k] = (r4(adjusted_rand_score(g, et)), r4(c))
        out[sem] = res
    r["49.11"] = out
    X, g = curvas(49, escala=True)
    out = {}
    for nom, Z in (("sin normalizar", X), ("normalizadas", znorm(X))):
        out[nom] = {k: r4(adjusted_rand_score(g, medoides(matriz(Z, Z, DIST[k]))[2])) for k in ("euclidiana", "DTW")}
    r["49.12"] = out
    out = {}
    for sem in (49, 50, 51):
        X, g = curvas(sem)
        entre = np.r_[0:4, 6:10]; ret = np.r_[4:6, 10:12]
        _, par, _ = medoides(matriz(X[entre], X[entre], DIST["DTW"]))
        cent = X[entre][list(par)]
        et = matriz(X[ret], cent, DIST["DTW"]).argmin(axis=1)
        out[sem] = (r4(adjusted_rand_score(g[ret], et)), tuple(int(entre[p]) for p in par))
    r["49.13"] = out
    return r


# ------------------------------------------------------------------ cap. 50
def detectores50(semilla=50):
    t, y, verdad = A.serie50(semilla=semilla)
    idx = np.arange(24, len(y))
    rr = y[idx] - y[idx - 24]
    train, val, test = idx < 300, (idx >= 300) & (idx < 350), idx >= 350
    s_if = -IsolationForest(random_state=semilla).fit(rr[train, None]).score_samples(rr[:, None])
    puntajes = {"IF": s_if, "absoluto": np.abs(rr), "positivo": rr}
    out = {}
    for k, s in puntajes.items():
        u = np.quantile(s[val], 0.98)
        a = s > u
        v = verdad[idx]
        tp = int(np.sum(a[test] & v[test])); fp = int(np.sum(a[test] & ~v[test])); fn = int(np.sum(~a[test] & v[test]))
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        out[k] = dict(tp=tp, fp=fp, fn=fn, f1=f1, umbral=float(u), alarmas=idx[test][a[test]])
    return dict(t=t, y=y, verdad=verdad, idx=idx, r=rr, test=test, res=out)


def cap50():
    r = {}
    d = detectores50()
    r["50.11"] = {k: (v["tp"], v["fp"], v["fn"], r4(v["umbral"]), r4(v["f1"])) for k, v in d["res"].items()}
    r["50.12"] = {s: {k: r4(detectores50(s)["res"][k]["f1"]) for k in ("IF", "absoluto")} for s in (50, 51, 52)}
    picos = (372, 401, 433, 466)
    ecos = [p + 24 for p in picos]
    r["50.13"] = {k: (sorted(set(ecos) & set(v["alarmas"].tolist())), int(np.sum(np.isin(v["alarmas"], np.arange(464, 470)))))
                  for k, v in d["res"].items()}
    return r


if __name__ == "__main__":
    for f in (cap43, cap44, cap45, cap46, cap47, cap48, cap49, cap50):
        for k, v in f().items():
            print(k, v)

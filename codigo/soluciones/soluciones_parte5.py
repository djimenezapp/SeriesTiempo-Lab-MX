"""Solucionario de los capítulos 25–34: ejercicios de programación.

Usa codigo/parte5/modelos_estimacion.py. Todos los datos son sintéticos y cada
ejercicio declara su semilla. Las variantes «oráculo» usan información que sólo
existe en simulación y no son estrategias operativas.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm, t as tdist, chi2
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parte5"))
import modelos_estimacion as M                                   # noqa: E402

mae, rmse = M.mae, M.rmse
r4 = lambda v: round(float(v), 4)


def ar1(n, phi, sd, rng, quemado=200):
    return lfilter([1.0], [1.0, -phi], rng.normal(0, sd, n + quemado))[quemado:]


# ------------------------------------------------------------------ cap. 25
def datos25(semilla=2511, n=300):
    rng = np.random.default_rng(semilla)
    X = M.regresores_calendario(n)
    met = ar1(n, 0.75, 1.0, rng)                      # predictor meteorológico
    u = ar1(n, 0.65, 1.5, rng)
    y = X @ np.array([40.0, 5.0, -2.0, 6.0]) + 2.0 * met + u
    return y, X, met


def pron_met(met, o, h):
    """AR(1) con media para el predictor, estimado con su historia hasta o."""
    z = met[:o]
    b = np.linalg.lstsq(np.column_stack([np.ones(o - 1), z[:-1]]), z[1:], rcond=None)[0]
    out, v = [], z[-1]
    for _ in range(h):
        v = b[0] + b[1] * v; out.append(v)
    return np.array(out)


def reg_ar_pron(y, Z, o, Zf, h):
    phi, beta = M.ajustar_reg_ar1(y[:o], Z[:o])
    U = y[o - 1] - Z[o - 1] @ beta
    return Zf @ beta + phi ** np.arange(1, h + 1) * U


def cap25():
    r = {}
    y, X, met = datos25()
    o, h = 276, 24
    Z = np.column_stack([X, met])
    mp = pron_met(met, o, h)
    esc = {"meteorología pronosticada": mp, "escenario −1": mp - 1, "escenario +1": mp + 1,
           "oráculo": met[o:]}
    r["25.11"] = {k: r4(mae(y[o:] - reg_ar_pron(y, Z, o, np.column_stack([X[o:], v]), h)))
                  for k, v in esc.items()}
    e = {"RegAR": {1: [], 12: []}, "MCO": {1: [], 12: []}}
    for o in range(216, 289, 12):
        h = min(12, 300 - o)
        Zf = np.column_stack([X[o:o + h], pron_met(met, o, h)])
        pa = reg_ar_pron(y, Z, o, Zf, h)
        b = np.linalg.lstsq(Z[:o], y[:o], rcond=None)[0]
        pm = Zf @ b
        for k, p in (("RegAR", pa), ("MCO", pm)):
            e[k][1].append(abs(y[o] - p[0]))
            if h == 12:
                e[k][12].append(abs(y[o + 11] - p[11]))
    r["25.12"] = {k: (r4(np.mean(v[1])), r4(np.mean(v[12]))) for k, v in e.items()}
    rng = np.random.default_rng(2513)
    n = 240
    x1 = rng.normal(size=n); x2 = x1 + 1e-5 * rng.normal(size=n)
    yy = 3 + 1.5 * x1 + 1.4 * x2 + ar1(n, 0.5, 1.0, rng)
    phi = 0.5
    D = np.column_stack([np.ones(n), x1, x2])
    Dz, w = D[1:] - phi * D[:-1], yy[1:] - phi * yy[:-1]
    b = np.linalg.lstsq(Dz, w, rcond=None)[0]
    b2 = np.linalg.lstsq(Dz[:, :2], w, rcond=None)[0]
    r["25.13"] = (round(float(np.linalg.cond(Dz)), 0), r4(b[1]), r4(b[2]), r4(b[1] + b[2]),
                  round(float(np.linalg.cond(Dz[:, :2])), 2), r4(b2[1]))
    return r


# ------------------------------------------------------------------ cap. 26
def cap26():
    r = {}
    rng = np.random.default_rng(2611)
    E = rng.normal(0, 0.1, (80, 2))
    normas = {}
    for fuera in (0.2, 0.6):
        A = np.array([[0.6, fuera], [fuera, 0.6]])
        y = np.array([1.0, 1.0])
        for e in E:
            y = A @ y + e
        normas[fuera] = (r4(max(abs(np.linalg.eigvals(A)))), float(np.linalg.norm(y)))
    r["26.11"] = normas
    # VARX con calendario conocido (seno anual) y meteorología AR(0.7) desconocida
    rng = np.random.default_rng(2612)
    n, T, q = 420, 390, 200
    A = np.array([[0.5, 0.2], [0.1, 0.4]]); c = np.array([2.5, -0.5])
    Ccal, Cmet = np.array([1.0, -0.6]), np.array([0.8, 0.5])
    S = np.array([[1.0, 0.3], [0.3, 0.5]])
    N = n + q
    cal = np.sin(2 * np.pi * (np.arange(N) - q) / 12)
    met = ar1(N, 0.7, 1.0, rng, 0)
    Ee = rng.normal(size=(N, 2)) @ np.linalg.cholesky(S).T
    Y = np.zeros((N, 2))
    for i in range(1, N):
        Y[i] = c + A @ Y[i - 1] + Ccal * cal[i] + Cmet * met[i] + Ee[i]
    Y, cal, met = Y[q:], cal[q:], met[q:]

    def ajusta(o, con_x):
        cols = [np.ones(o - 1), Y[:o - 1]] + ([cal[1:o], met[1:o]] if con_x else [])
        return np.linalg.lstsq(np.column_stack(cols), Y[1:o], rcond=None)[0]

    def pron(K, o, h, xc=None, xm=None):
        y, out = Y[o - 1].copy(), []
        for i in range(h):
            y = K[0] + K[1:3].T @ y + (K[3] * xc[i] + K[4] * xm[i] if xc is not None else 0)
            out.append(y)
        return np.array(out)

    h = n - T
    Kx, Kv = ajusta(T, True), ajusta(T, False)
    pm = pron_met(met, T, h)
    casos = {"VARX": pron(Kx, T, h, cal[T:], pm), "VAR": pron(Kv, T, h),
             "VARX oráculo": pron(Kx, T, h, cal[T:], met[T:])}
    r["26.12"] = {k: tuple(np.round(np.mean(np.abs(Y[T:] - p), 0), 4)) for k, p in casos.items()}
    acum = {k: {1: [], 12: []} for k in ("VARX", "VAR")}
    for o in range(300, 409, 12):
        Kx, Kv = ajusta(o, True), ajusta(o, False)
        px = pron(Kx, o, 12, cal[o:o + 12], pron_met(met, o, 12)); pv = pron(Kv, o, 12)
        for k, p in (("VARX", px), ("VAR", pv)):
            acum[k][1].append(np.abs(Y[o] - p[0])); acum[k][12].append(np.abs(Y[o + 11] - p[11]))
    r["26.13"] = {k: {hh: tuple(np.round(np.mean(v, 0), 4)) for hh, v in d.items()} for k, d in acum.items()}
    return r


# ------------------------------------------------------------------ cap. 27
def garch_sim(z, w, a, b, quemado=300, cambio=None, nuevos=None):
    n = len(z); h = np.empty(n); rr = np.empty(n)
    hp = w / (1 - a - b); rp = 0.0
    for t in range(n):
        if cambio is not None and t == cambio + quemado:
            w, a, b = nuevos
        h[t] = w + a * rp ** 2 + b * hp if t > 0 else hp
        rr[t] = np.sqrt(h[t]) * z[t]
        rp, hp = rr[t], h[t]
    return rr[quemado:], h[quemado:]


def cap27():
    r = {}
    rng = np.random.default_rng(2711)
    z = rng.standard_t(5, 6300) * np.sqrt(3 / 5)
    rr, _ = garch_sim(z, .12, .11, .83)
    zz = z[300:]
    kurt = np.mean((zz - zz.mean()) ** 4) / np.var(zz) ** 2
    r["27.11"] = (r4(np.var(zz)), r4(kurt), r4(np.var(rr)))
    rng = np.random.default_rng(2712)
    z = rng.standard_normal(2300)
    rr, h = garch_sim(z, .12, .11, .83)
    zs2 = rr ** 2 / h
    ac = lambda v, k: r4(M.acf_res(v, k)[k - 1])
    r["27.12"] = {k: (ac(v, 1), ac(v, 5)) for k, v in (("r", rr), ("r2", rr ** 2), ("z2 oráculo", zs2))}
    rng = np.random.default_rng(2713)
    z = rng.standard_normal(2200)
    rr, h = garch_sim(z, .12, .11, .83, cambio=1200, nuevos=(.12, .18, .78))
    T = 1200
    p = M.ajustar_garch(rr[:T])
    H = M.variance(rr, p, rr[:T].var())
    hg, hc = H[T:], np.full(len(rr) - T, np.mean(rr[:T] ** 2))
    r["27.13"] = {"GARCH": (r4(M.qlike(rr[T:] ** 2, hg)), r4(rmse(hg - h[T:]))),
                  "constante": (r4(M.qlike(rr[T:] ** 2, hc)), r4(rmse(hc - h[T:])))}
    return r


# ------------------------------------------------------------------ cap. 28
def cap28():
    r = {}
    rng = np.random.default_rng(2811)
    n = 100
    x = rng.normal(size=n); v = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x, x + 1e-8 * v])
    y = 1 + 2 * x + rng.normal(0, 0.1, n)
    b_svd = np.linalg.lstsq(X, y, rcond=None)[0]
    try:
        b_ne = np.linalg.solve(X.T @ X, X.T @ y)
    except np.linalg.LinAlgError:
        b_ne = np.full(3, np.nan)
    b_r = np.linalg.solve(X.T @ X + 0.01 * np.eye(3), X.T @ y)
    r["28.11"] = (float(np.linalg.cond(X)),
                  {k: (r4(rmse(y - X @ b)), float(np.linalg.norm(b)))
                   for k, b in (("SVD", b_svd), ("normales", b_ne), ("ridge", b_r))})
    rng = np.random.default_rng(2812)
    x = np.linspace(0, 10, 100); sd = 0.5 + 0.35 * x
    X = np.column_stack([np.ones(100), x]); beta = np.array([2.0, 1.5])
    est = {"MCO": [], "MCP": [], "MCP mal": []}; cub = {"clásico": [], "HC0": []}
    for _ in range(500):
        y = X @ beta + rng.normal(0, sd)
        b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
        XtXi = np.linalg.inv(X.T @ X)
        se_c = np.sqrt(np.diag(e @ e / 98 * XtXi))
        se_h = np.sqrt(np.diag(XtXi @ (X.T * e ** 2) @ X @ XtXi))
        cub["clásico"].append(np.abs(b - beta) <= tdist.ppf(.975, 98) * se_c)
        cub["HC0"].append(np.abs(b - beta) <= 1.96 * se_h)
        est["MCO"].append(b)
        for k, w in (("MCP", 1 / sd ** 2), ("MCP mal", sd ** 2)):
            est[k].append(np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y)))
    rm = {k: tuple(np.round(np.sqrt(np.mean((np.array(v) - beta) ** 2, 0)), 4)) for k, v in est.items()}
    r["28.12"] = (rm["MCO"], rm["MCP"], {k: tuple(np.round(np.mean(v, 0), 3)) for k, v in cub.items()})
    r["28.13"] = rm["MCP mal"]
    return r


# ------------------------------------------------------------------ cap. 29
def ar1_estacionario(n, mu, phi, s, rng):
    e = rng.normal(0, s, n); e[0] /= np.sqrt(1 - phi ** 2)
    return mu + lfilter([1.0], [1.0, -phi], e)


def cap29():
    r = {}
    res = {}
    for n, sem in ((20, 2931), (500, 3411)):
        rng = np.random.default_rng(sem)
        est = np.array([[M.ajustar_ar1_mv(x, ex).x[1] for ex in (False, True)]
                        for x in (ar1_estacionario(n, 5, .7, 1.2, rng) for _ in range(200))])
        res[n] = (tuple(np.round(est.mean(0), 4)), tuple(np.round(np.sqrt(np.mean((est - .7) ** 2, 0)), 4)))
    r["29.11"] = res
    rng = np.random.default_rng(2912)
    x = ar1_estacionario(80, 5, .97, 1.0, rng)
    rej = np.r_[np.linspace(0.5, 0.995, 100), .85, .95, .99]
    prof = M.perfil_phi(x, rej)
    k = int(np.argmin(prof[:100]))
    r["29.12"] = (r4(rej[k]), {p: r4(v - prof[k]) for p, v in zip((.85, .95, .99), prof[100:])})
    rng = np.random.default_rng(2913)
    z = rng.standard_t(5, 700) * np.sqrt(3 / 5)
    x = 5 + lfilter([1.0], [1.0, -0.6], z)
    def nll(v, xx, dist):
        m, p, ls = v; s = np.exp(ls); e = (xx[1:] - m) - p * (xx[:-1] - m)
        if dist == "normal":
            return -np.sum(norm.logpdf(e, scale=s))
        sc = s * np.sqrt(3 / 5)
        return -np.sum(tdist.logpdf(e / sc, 5) - np.log(sc))
    out = {}
    for d in ("normal", "t5"):
        f = minimize(nll, [x[:500].mean(), .3, 0.0], args=(x[:500], d), method="Nelder-Mead",
                     options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-10}).x
        m, p, ls = f; s = np.exp(ls)
        e = (x[500:] - m) - p * (x[499:-1] - m)
        if d == "normal":
            lp = norm.logpdf(e, scale=s); q = 1.96 * s
        else:
            sc = s * np.sqrt(3 / 5); lp = tdist.logpdf(e / sc, 5) - np.log(sc); q = tdist.ppf(.975, 5) * sc
        out[d] = (r4(-lp.mean()), round(float(np.mean(np.abs(e) <= q)), 3))
    r["29.13"] = out
    return r


# ------------------------------------------------------------------ cap. 30
def cap30():
    r = {}
    rng = np.random.default_rng(30)
    E = rng.normal(size=(1500, 240 + 250))
    tasas, Ys = {}, {}
    for phi in (0.0, 0.65):
        Y = lfilter([1.0], [1.0, -phi], E, axis=1)[:, 250:]
        Ys[phi] = Y
        m = Y.mean(1); se_i = Y.std(1, ddof=1) / np.sqrt(240)
        p_t = 2 * tdist.sf(np.abs(m / se_i), 239)
        p_h = 2 * norm.sf(np.abs(m / M.se_hac_media(Y, 12)))
        tasas[phi] = (r4(np.mean(p_t < .05)), r4(np.mean(p_h < .05)))
    r["30.11"] = tasas
    Y = Ys[0.65]; m = Y.mean(1)
    r["30.12"] = {L: r4(np.mean(2 * norm.sf(np.abs(m / M.se_hac_media(Y, L))) < .05)) for L in (0, 4, 8, 12, 24, 48)}
    p = M.potencia30(medias=(0.0, 0.1, 0.2, 0.4))
    r["30.13"] = {k: tuple(np.round(v / 100, 4)) for k, v in p["tasas"].items()}
    return r


# ------------------------------------------------------------------ cap. 31
def ar_mco(x, p, lo, hi):
    X = np.column_stack([np.ones(hi - lo)] + [x[lo - j:hi - j] for j in range(1, p + 1)])
    return np.linalg.lstsq(X, x[lo:hi], rcond=None)[0], X


def cap31():
    r = {}
    rng = np.random.default_rng(3111)
    x = lfilter([1.0], [1.0, -0.65, 0.26], rng.normal(size=700))[200:]
    out = {}
    for p in (1, 2):
        b, X = ar_mco(x, p, 2, 500)
        e = x[2:] - X @ b
        Q, pv = M.ljung_box(e, 12, p)
        out[f"AR({p})"] = (r4(M.acf_res(e, 2)[0]), r4(M.acf_res(e, 2)[1]), round(Q, 2), float(pv))
    r["31.11"] = out
    rng = np.random.default_rng(3112)
    z = rng.standard_normal(4300); rr = np.zeros(4300); h = np.zeros(4300)
    for t in range(4300):
        h[t] = 0.3 + 0.65 * (rr[t - 1] ** 2 if t else 0.0)
        rr[t] = np.sqrt(h[t]) * z[t]
    rr, h = rr[300:], h[300:]
    r["31.12"] = (r4(M.acf_res(rr, 1)[0]), r4(M.acf_res(rr ** 2, 1)[0]), r4(M.acf_res(rr ** 2 / h, 1)[0]))
    rng = np.random.default_rng(3113)
    x = lfilter([1.0], [1.0, -0.6], rng.normal(size=560))[200:]
    val = {}
    for p in (1, 2, 3):
        b, _ = ar_mco(x, p, 3, 200)
        pred = [b[0] + sum(b[j] * x[t - j] for j in range(1, p + 1)) for t in range(200, 260)]
        val[p] = mae(x[200:260] - np.array(pred))
    g = min(val, key=val.get)
    b, _ = ar_mco(x, g, 3, 260)
    pred = np.array([b[0] + sum(b[j] * x[t - j] for j in range(1, g + 1)) for t in range(260, 360)])
    e = x[260:360] - pred
    r["31.13"] = ({p: r4(v) for p, v in val.items()}, g, r4(mae(e)), r4(M.acf_res(e, 1)[0]))
    return r


# ------------------------------------------------------------------ cap. 32
def cap32():
    r = {}
    rng = np.random.default_rng(3211)
    n = 480; t = np.arange(n); reg = ((t % 12) >= 6).astype(int)
    esc = np.where(reg == 1, 2.0, 0.7)
    y = 20 + 0.05 * t + esc * rng.standard_normal(n)
    X = np.column_stack([np.ones(n), t])
    b = np.linalg.lstsq(X[:360], y[:360], rcond=None)[0]
    e = y - X @ b
    s_hat = np.array([np.sqrt(np.mean(e[:360][reg[:360] == k] ** 2)) for k in (0, 1)])
    w = 1 / s_hat[reg[:360]]
    bw = np.linalg.lstsq(X[:360] * w[:, None], y[:360] * w, rcond=None)[0]
    zt = (y[360:] - X[360:] @ bw) / s_hat[reg[360:]]
    eo = y[360:] - X[360:] @ b
    r["32.11"] = (tuple(np.round(s_hat, 4)),
                  tuple(r4(np.std(zt[reg[360:] == k])) for k in (0, 1)),
                  tuple(r4(np.std(eo[reg[360:] == k])) for k in (0, 1)))
    rng = np.random.default_rng(3212)
    x = np.linspace(0, 8, 160); s = 0.5 + 0.35 * x; X = np.column_stack([np.ones(160), x])
    pend = {"MCO": [], "MCP": []}; cob = {"clásico": [], "HC1": [], "MCP": []}
    for _ in range(400):
        y = 3 + 1.4 * x + s * rng.standard_normal(160)
        b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
        XtXi = np.linalg.inv(X.T @ X)
        se_c = np.sqrt(e @ e / 158 * XtXi[1, 1])
        se_h = np.sqrt((XtXi @ (X.T * e ** 2) @ X @ XtXi)[1, 1] * 160 / 158)
        bw = np.linalg.lstsq(X / s[:, None], y / s, rcond=None)[0]
        se_w = np.sqrt(np.linalg.inv((X / s[:, None]).T @ (X / s[:, None]))[1, 1])
        pend["MCO"].append(b[1]); pend["MCP"].append(bw[1])
        q = tdist.ppf(.975, 158)
        cob["clásico"].append(abs(b[1] - 1.4) <= q * se_c)
        cob["HC1"].append(abs(b[1] - 1.4) <= q * se_h)
        cob["MCP"].append(abs(bw[1] - 1.4) <= 1.96 * se_w)
    r["32.12"] = ({k: r4(np.sqrt(np.mean((np.array(v) - 1.4) ** 2))) for k, v in pend.items()},
                  {k: r4(np.mean(v)) for k, v in cob.items()})
    rng = np.random.default_rng(3213)
    n = 1200; t = np.arange(n); reg = ((t % 12) >= 6).astype(int)
    esc = np.where(reg == 1, 2.0, 0.7)
    y = 8 + esc * rng.standard_normal(n)
    tr, te = slice(0, 600), slice(600, n)
    mu = y[tr].mean(); sd = y[tr].std(ddof=1)
    sr = np.array([y[tr][reg[tr] == k].std(ddof=1) for k in (0, 1)])
    cons = np.abs(y[te] - mu) <= 1.96 * sd
    est = np.abs(y[te] - mu) <= 1.96 * sr[reg[te]]
    r["32.13"] = (round(2 * 1.96 * sd, 3), tuple(round(100 * cons[reg[te] == k].mean(), 2) for k in (0, 1)),
                  tuple(round(100 * est[reg[te] == k].mean(), 2) for k in (0, 1)),
                  tuple(np.round(2 * 1.96 * sr, 3)))
    return r


# ------------------------------------------------------------------ cap. 33
def cap33():
    r = {}
    rng = np.random.default_rng(3311)
    x = lfilter([1.0], [1.0, -0.65, 0.26], rng.standard_normal(290))[250:]
    tab = M.criterios_ar(x)
    r["33.10"] = {k: (int(tab[np.argmin(tab[:, j]), 0]), r4(tab[:, j].min()))
                  for k, j in (("AIC", 2), ("BIC", 3), ("AICc", 4))}
    tasas = {}
    for n in (40, 300):
        el = []
        for s in range(33000, 33100):
            rng = np.random.default_rng(s)
            x = lfilter([1.0], [1.0, -0.65, 0.26], rng.standard_normal(n + 250))[250:]
            tb = M.criterios_ar(x)
            el.append([int(tb[np.argmin(tb[:, j]), 0]) for j in (2, 3, 4)])
        el = np.array(el)
        tasas[n] = tuple(int(np.sum(el[:, j] == 2)) for j in range(3))
    r["33.11"] = tasas
    rng = np.random.default_rng(3313)
    niv, dif = [], []
    for _ in range(100):
        w = np.cumsum(rng.standard_normal(300))
        niv.append(int(M.criterios_ar(w)[:, 2].argmin())); dif.append(int(M.criterios_ar(np.diff(w))[:, 2].argmin()))
    r["33.12"] = (int(np.sum(np.array(niv) == 1)), int(np.sum(np.array(dif) == 0)))
    return r


# ------------------------------------------------------------------ cap. 34
def predecir_ventana(y, h, j, W=None):
    if W is None or j != 2:
        return M.predecir34(y, h, j)
    o = len(y); t = np.arange(o - W, o)
    X = np.column_stack([np.ones(W), t, np.sin(2 * np.pi * t / 12), np.cos(2 * np.pi * t / 12)])
    b = np.linalg.lstsq(X, y[o - W:], rcond=None)[0]
    tt = o + h - 1
    return np.array([1, tt, np.sin(2 * np.pi * tt / 12), np.cos(2 * np.pi * tt / 12)]) @ b


def mae_or(y, origenes, W=None):
    return np.array([[np.mean([abs(y[o + h - 1] - predecir_ventana(y[:o], h, j, W)) for o in origenes])
                      for h in M.H34] for j in range(3)])


def cap34():
    r = {}
    rng = np.random.default_rng(34)
    t = np.arange(120)
    y = 30 + 0.18 * t + 5 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 120)
    out = {}
    for nom, W in (("expansiva", None), ("48 meses", 48)):
        val = mae_or(y, range(72, 92), W); pr = mae_or(y, range(96, 116), W)
        j = int(np.argmin(val.mean(1)))
        out[nom] = (M.METODOS34[j], tuple(np.round(pr[j], 3)))
    r["34.11"] = out
    y2 = y.copy(); y2[96:] += 12
    pr = mae_or(y2, range(96, 116)); prw = mae_or(y2, range(96, 116), 48)
    r["34.12"] = ({M.METODOS34[j]: round(float(pr[j, 0]), 3) for j in range(3)}, round(float(prw[2, 0]), 3))
    rng = np.random.default_rng(3413)
    d = rng.binomial(1, 0.2, 300) * rng.poisson(4, 300)
    tr, te = d[:200], d[200:]
    esc = np.mean(np.abs(np.diff(tr)))
    pron = {"cero": np.zeros(100), "media": np.full(100, tr.mean()), "ingenuo": d[199:299]}               # último valor observado, a un paso
    r["34.13"] = (round(float(np.mean(te == 0)), 2), round(float(esc), 4),
                  {k: (round(mae(te - p), 3), round(rmse(te - p), 3), round(mae(te - p) / esc, 3),
                       round(float(np.mean(te - p)), 3)) for k, p in pron.items()})
    return r


if __name__ == "__main__":
    for f in (cap25, cap26, cap27, cap28, cap29, cap30, cap31, cap32, cap33, cap34):
        for k, v in f().items():
            print(k, v)

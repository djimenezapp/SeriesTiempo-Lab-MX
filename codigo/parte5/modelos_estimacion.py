"""Capítulos 25–34: regresores externos, VAR, GARCH, mínimos cuadrados,
máxima verosimilitud, inferencia, residuos, heterocedasticidad, criterios de
información y validación temporal.

Todo se implementa con numpy/scipy para que cada fórmula sea visible.
Semilla = número de capítulo.

Ejecutar:  python modelos_estimacion.py      (imprime los resultados de los caps. 25–34)
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.stats import norm, t as tdist, chi2


def mae(e):
    return float(np.mean(np.abs(e)))


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


# ================================================================ cap. 25
def regresores_calendario(n):
    """Constante, seno y coseno anuales e indicador de diciembre (t = 11 mod 12)."""
    t = np.arange(n)
    return np.column_stack([np.ones(n), np.sin(2 * np.pi * t / 12),
                            np.cos(2 * np.pi * t / 12), (t % 12 == 11).astype(float)])


def perfil_reg_ar1(y, X, phi):
    """Cuasi-diferencias: (y_t − φy_{t−1}) = (x_t − φx_{t−1})β + ε_t."""
    w = y[1:] - phi * y[:-1]
    Z = X[1:] - phi * X[:-1]
    b = np.linalg.lstsq(Z, w, rcond=None)[0]
    return float(np.sum((w - Z @ b) ** 2)), b


def ajustar_reg_ar1(y, X):
    r = minimize_scalar(lambda p: perfil_reg_ar1(y, X, p)[0],
                        bounds=(-0.98, 0.98), method="bounded")
    return r.x, perfil_reg_ar1(y, X, r.x)[1]


def cap25():
    n, T, h = 240, 216, 24
    X = regresores_calendario(n)
    rng = np.random.default_rng(25)
    u = lfilter([1.0], [1.0, -0.65], rng.normal(0, 1.5, n + 200))[200:]
    y = X @ np.array([40.0, 5.0, -2.0, 6.0]) + u
    phi, beta = ajustar_reg_ar1(y[:T], X[:T])
    U = y[T - 1] - X[T - 1] @ beta
    pred = X[T:] @ beta + phi ** np.arange(1, h + 1) * U
    b_mco = np.linalg.lstsq(X[:T], y[:T], rcond=None)[0]
    pron = {"Regresión con errores AR(1)": pred,
            "MCO sin dinámica": X[T:] @ b_mco,
            "Ingenuo estacional": np.r_[y[T - 12:T], y[T - 12:T]]}
    tabla = {k: (mae(y[T:] - p), rmse(y[T:] - p)) for k, p in pron.items()}
    return dict(y=y, X=X, T=T, phi=phi, beta=beta, pron=pron, tabla=tabla)


# ================================================================ cap. 26
def ajustar_var(Y, x=None):
    """VAR(1) o VARX(1) por MCO ecuación por ecuación. K: regresores × respuestas."""
    cols = [np.ones(len(Y) - 1), Y[:-1]]
    if x is not None:
        cols.append(x[1:])
    X = np.column_stack(cols)
    K = np.linalg.lstsq(X, Y[1:], rcond=None)[0]
    E = Y[1:] - X @ K
    return K, E


def pronosticar_var(K, y_ult, h, x_fut=None):
    c, A = K[0], K[1:3].T
    out, y = [], y_ult.copy()
    for i in range(h):
        y = c + A @ y + (K[3] * x_fut[i] if x_fut is not None else 0)
        out.append(y)
    return np.array(out)


def cap26():
    n, T = 420, 390
    A = np.array([[0.5, 0.2], [0.1, 0.4]])
    c = np.array([2.5, -0.5])               # media sin calendario: (5, 0)
    Cx = np.array([1.0, -0.6])
    S = np.array([[1.0, 0.3], [0.3, 0.5]])
    quemado = 200
    N = n + quemado
    rng = np.random.default_rng(26)
    E = rng.normal(size=(N, 2)) @ np.linalg.cholesky(S).T
    x = np.sin(2 * np.pi * (np.arange(N) - quemado) / 12)
    Y = np.zeros((N, 2)); Y[0] = [5.0, 0.0]
    for i in range(1, N):
        Y[i] = c + A @ Y[i - 1] + Cx * x[i] + E[i]
    Y, x = Y[quemado:], x[quemado:]
    Kv, Ev = ajustar_var(Y[:T])
    Kx, Ex = ajustar_var(Y[:T], x[:T])
    pv = pronosticar_var(Kv, Y[T - 1], n - T)
    px = pronosticar_var(Kx, Y[T - 1], n - T, x[T:])
    radio = max(abs(np.linalg.eigvals(Kx[1:3].T)))
    tabla = {"VAR(1)": np.mean(np.abs(Y[T:] - pv), 0),
             "VARX(1)": np.mean(np.abs(Y[T:] - px), 0)}
    return dict(Y=Y, x=x, T=T, Kv=Kv, Kx=Kx, Sigma=Ex.T @ Ex / len(Ex),
                radio=radio, pv=pv, px=px, tabla=tabla)


# ================================================================ cap. 27
def simular_garch(n, w, a, b, semilla, quemado=300):
    rng = np.random.default_rng(semilla)
    z = rng.standard_normal(n + quemado)
    h = np.empty(n + quemado); r = np.empty(n + quemado)
    hp, rp = w / (1 - a - b), 0.0
    for t in range(n + quemado):
        h[t] = w + a * rp ** 2 + b * hp if t > 0 else w / (1 - a - b)
        r[t] = np.sqrt(h[t]) * z[t]
        rp, hp = r[t], h[t]
    return r[quemado:], h[quemado:]


def decodificar(v):
    """ω > 0, α, β > 0 y α + β < 0.999 por construcción."""
    w = np.exp(v[0]); d = 1 + np.exp(v[1]) + np.exp(v[2])
    return w, 0.999 * np.exp(v[1]) / d, 0.999 * np.exp(v[2]) / d


def variance(x, params, initial):
    w, a, b = params
    rhs = np.r_[initial, w + a * x[:-1] ** 2]
    return lfilter([1.0], [1.0, -b], rhs)


def ajustar_garch(x):
    ini = x.var()
    def nll(v):
        H = variance(x, decodificar(v), ini)
        return 0.5 * np.sum(np.log(2 * np.pi * H) + x * x / H)
    mejor = None
    for s in [(np.log(ini * .1), -1, 1), (np.log(ini * .05), -2, 2), (np.log(.1), 0, 0)]:
        r = minimize(nll, s, method="Nelder-Mead",
                     options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-10})
        if mejor is None or r.fun < mejor.fun:
            mejor = r
    return decodificar(mejor.x)


def qlike(r2, h):
    return float(np.mean(np.log(h) + r2 / h))


def cap27():
    r, h = simular_garch(1600, 0.12, 0.11, 0.83, semilla=27)
    T = 1200
    p = ajustar_garch(r[:T])
    H = variance(r, p, r[:T].var())          # a un paso, actualizada con r_{t−1}
    hg = H[T:]; hc = np.full(400, np.mean(r[:T] ** 2))
    tabla = {"GARCH(1,1)": (qlike(r[T:] ** 2, hg), rmse(hg - h[T:])),
             "Varianza constante": (qlike(r[T:] ** 2, hc), rmse(hc - h[T:]))}
    return dict(r=r, h=h, H=H, T=T, params=p, tabla=tabla)


# ================================================================ cap. 28
def cap28():
    rng = np.random.default_rng(28)
    x = np.linspace(0, 10, 100)
    sd = 0.5 + 0.35 * x
    y = 2 + 1.5 * x + rng.normal(0, sd)
    X = np.column_stack([np.ones(100), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    s2 = e @ e / (100 - 2)
    se_clas = np.sqrt(np.diag(s2 * XtXi))
    se_hc0 = np.sqrt(np.diag(XtXi @ (X.T * e ** 2) @ X @ XtXi))
    w = 1 / sd ** 2
    bw = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
    return dict(x=x, y=y, b_mco=b, b_mcp=bw, se_clas=se_clas, se_hc0=se_hc0)


# ================================================================ cap. 29
def nll(v, x, exact):
    m, p, logs = v
    s2 = np.exp(2 * logs); z = x - m
    e = z[1:] - p * z[:-1]
    val = 0.5 * ((len(x) - 1) * np.log(2 * np.pi * s2) + e @ e / s2)
    if exact:
        v0 = s2 / (1 - p * p)
        val += 0.5 * (np.log(2 * np.pi * v0) + z[0] ** 2 / v0)
    return val


def ajustar_ar1_mv(x, exact):
    cotas = [(None, None), (-0.99, 0.99), (None, None)]
    r = minimize(nll, [x.mean(), 0.0, np.log(x.std())], args=(x, exact),
                 method="L-BFGS-B", bounds=cotas)
    return r


def perfil_phi(x, rejilla):
    """Para cada φ fijo se reoptimizan media y escala (verosimilitud exacta)."""
    vals = []
    for p in rejilla:
        f = lambda v: nll([v[0], p, v[1]], x, True)
        r = minimize(f, [x.mean(), np.log(x.std())], method="L-BFGS-B")
        vals.append(r.fun)
    return np.array(vals)


def cap29():
    rng = np.random.default_rng(29)
    x = 5 + lfilter([1.0], [1.0, -0.7], rng.normal(0, 1.2, 420))[300:]
    rc, re = ajustar_ar1_mv(x, False), ajustar_ar1_mv(x, True)
    rejilla = np.linspace(0.0, 0.98, 99)
    prof = perfil_phi(x, rejilla)
    def fila(r):
        return r.x[0], r.x[1], np.exp(r.x[2]), r.fun, r.success
    return dict(x=x, cond=fila(rc), exacta=fila(re), rejilla=rejilla, perfil=prof)


# ================================================================ cap. 30
def se_hac_media(Y, L):
    n = Y.shape[-1]
    u = Y - Y.mean(axis=-1, keepdims=True)
    lr = (u * u).sum(axis=-1) / n
    for j in range(1, L + 1):
        lr += 2 * (1 - j / (L + 1)) * (u[..., j:] * u[..., :-j]).sum(axis=-1) / n
    return np.sqrt(np.maximum(lr, 1e-15) / n)


def cap30(R=1500, n=240, phi=0.65, L=12, quemado=250):
    rng = np.random.default_rng(30)
    Y = lfilter([1.0], [1.0, -phi], rng.normal(size=(R, n + quemado)), axis=1)[:, quemado:]
    m = Y.mean(axis=1)
    se_iid = Y.std(axis=1, ddof=1) / np.sqrt(n)
    p_t = 2 * tdist.sf(np.abs(m / se_iid), n - 1)
    se_hac = se_hac_media(Y, L)
    p_hac = 2 * norm.sf(np.abs(m / se_hac))
    return dict(tasa_t=100 * np.mean(p_t < .05), tasa_hac=100 * np.mean(p_hac < .05),
                primera=(m[0], se_iid[0], se_hac[0], p_t[0], p_hac[0]))


# ================================================================ cap. 31
def acf_res(e, m):
    u = e - e.mean()
    return np.array([u[j:] @ u[:-j] / (u @ u) for j in range(1, m + 1)])


def ljung_box(e, m, d=0):
    """Q de Ljung–Box con m rezagos; referencia χ² con m − d grados de libertad."""
    n = len(e); r = acf_res(e, m)
    Q = n * (n + 2) * np.sum(r * r / (n - np.arange(1, m + 1)))
    return Q, chi2.sf(Q, m - d)


def cap31():
    rng = np.random.default_rng(31)
    x = lfilter([1.0], [1.0, -0.72], rng.normal(0, 1, 560))[200:]
    t = x[1:]                                         # 359 objetivos comunes
    X = np.column_stack([np.ones(len(t)), x[:-1]])
    b = np.linalg.lstsq(X, t, rcond=None)[0]
    res = {"Media": t - t.mean(), "AR(1)": t - X @ b}
    tabla = {k: (acf_res(e, 1)[0], *ljung_box(e, 12, d), rmse(e))
             for (k, e), d in zip(res.items(), (0, 1))}
    return dict(x=x, b=b, res=res, tabla=tabla)


# ================================================================ cap. 32
def lm_varianza(r, Z):
    """Breusch–Pagan studentizado (Koenker): n R² de la regresión de r² en Z."""
    u = r ** 2
    g = np.linalg.lstsq(Z, u, rcond=None)[0]
    R2 = 1 - np.sum((u - Z @ g) ** 2) / np.sum((u - u.mean()) ** 2)
    LM = len(u) * R2
    return LM, chi2.sf(LM, Z.shape[1] - 1)


def cap32():
    rng = np.random.default_rng(32)
    x = np.linspace(0, 8, 400)
    sigma = 0.5 + 0.35 * x
    y = 3 + 1.4 * x + sigma * rng.standard_normal(400)
    X = np.column_stack([np.ones(400), x])
    ols = np.linalg.lstsq(X, y, rcond=None)[0]
    wls = np.linalg.lstsq(X / sigma[:, None], y / sigma, rcond=None)[0]
    e = y - X @ ols
    z = (y - X @ wls) / sigma
    mitades = [np.std(v, ddof=1) for v in (e[:200], e[200:], z[:200], z[200:])]
    return dict(x=x, y=y, e=e, z=z, ols=ols, wls=wls,
                lm_mco=lm_varianza(e, X), lm_z=lm_varianza(z, X), mitades=mitades)


# ================================================================ cap. 33
def criterios_ar(x, P=6):
    """AR(0..P) por MCO sobre los mismos n = len(x) − P objetivos."""
    n = len(x) - P; target = x[P:]; filas = []
    for p in range(P + 1):
        X = np.column_stack([np.ones(n)] + [x[P - j:len(x) - j] for j in range(1, p + 1)])
        b = np.linalg.lstsq(X, target, rcond=None)[0]
        s2 = np.mean((target - X @ b) ** 2)
        ll = -n / 2 * (np.log(2 * np.pi * s2) + 1)
        k = p + 2                                     # intercepto y varianza
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll
        aicc = aic + 2 * k * (k + 1) / (n - k - 1)
        filas.append((p, ll, aic, bic, aicc))
    return np.array(filas)


def cap33():
    rng = np.random.default_rng(33)
    x = lfilter([1.0], [1.0, -0.65, 0.26], rng.standard_normal(500))[200:]
    return dict(x=x, tabla=criterios_ar(x))


# ================================================================ cap. 34
H34 = (1, 3, 4)
METODOS34 = ("Ingenuo estacional", "Deriva", "Regresión estacional")


def predecir34(y, h, j):
    """Pronóstico a h pasos desde el origen o = len(y) (sólo usa y[:o])."""
    o = len(y)
    if j == 0:
        return y[o - 12 + (h - 1) % 12]
    if j == 1:
        return y[-1] + h * (y[-1] - y[0]) / (o - 1)
    t = np.arange(o)
    X = np.column_stack([np.ones(o), t, np.sin(2 * np.pi * t / 12), np.cos(2 * np.pi * t / 12)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    tt = o + h - 1
    return np.array([1, tt, np.sin(2 * np.pi * tt / 12), np.cos(2 * np.pi * tt / 12)]) @ b


def mae_origenes(y, origenes):
    errores = np.array([[[y[o + h - 1] - predecir34(y[:o], h, j) for h in H34]
                         for o in origenes] for j in range(3)])
    return np.abs(errores).mean(axis=1)               # métodos × horizontes


def cap34():
    rng = np.random.default_rng(34)
    t = np.arange(120)
    y = 30 + 0.18 * t + 5 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 120)
    val = mae_origenes(y, range(72, 92))
    elegido = int(np.argmin(val.mean(axis=1)))
    prueba = mae_origenes(y, range(96, 116))
    D12 = np.mean(np.abs(y[12:72] - y[:60]))          # denominador MASE estacional
    return dict(y=y, val=val, prueba=prueba, elegido=elegido, D12=D12,
                mase=prueba[elegido] / D12)


if __name__ == "__main__":
    r = cap25()
    print("Cap. 25  φ =", round(r["phi"], 4), " β =", r["beta"].round(4))
    for k, (a, b) in r["tabla"].items():
        print(f"   {k:30s} MAE {a:.3f}  RMSE {b:.3f}")
    r = cap26()
    print("Cap. 26  radio espectral VARX =", round(r["radio"], 4),
          " coef. externos =", r["Kx"][3].round(4))
    print("   A estimada:", r["Kx"][1:3].T.round(4).tolist(), " c:", r["Kx"][0].round(4))
    for k, v in r["tabla"].items():
        print(f"   {k:8s} MAE var1 {v[0]:.3f}  var2 {v[1]:.3f}")
    r = cap27()
    w, a, b = r["params"]
    print(f"Cap. 27  ω={w:.4f} α={a:.4f} β={b:.4f} persistencia={a + b:.4f}")
    for k, (q, e) in r["tabla"].items():
        print(f"   {k:20s} QLIKE {q:.4f}  RMSE {e:.4f}")
    r = cap28()
    print("Cap. 28  MCO", r["b_mco"].round(4), " MCP", r["b_mcp"].round(4),
          " EE clásico", r["se_clas"].round(4), " EE HC0", r["se_hc0"].round(4))
    r = cap29()
    for k in ("cond", "exacta"):
        m, p, s, f, ok = r[k]
        print(f"Cap. 29  {k:7s} μ={m:.4f} φ={p:.4f} σ={s:.4f}  NLL={f:.4f}  conv={ok}")
    r = cap30()
    m, s1, s2, p1, p2 = r["primera"]
    print(f"Cap. 30  rechazos t iid {r['tasa_t']:.2f} %  HAC {r['tasa_hac']:.2f} %")
    print(f"   primera trayectoria: media {m:.3f}, EE {s1:.4f} / {s2:.4f}, p {p1:.4f} / {p2:.4f}")
    r = cap31()
    print("Cap. 31  AR(1) b =", r["b"].round(4))
    for k, (a, Q, p, e) in r["tabla"].items():
        print(f"   {k:6s} ACF(1) {a:.4f}  Q {Q:.2f}  p {p:.4f}  RMSE {e:.4f}")
    r = cap32()
    print("Cap. 32  MCO", r["ols"].round(4), " MCP", r["wls"].round(4))
    print("   LM residuos MCO {:.3f} (p {:.2g})  LM estandarizados {:.3f} (p {:.3f})".format(*r["lm_mco"], *r["lm_z"]))
    print("   desviaciones por mitades:", np.round(r["mitades"], 3))
    print("Cap. 33  p      logL       AIC       BIC      AICc")
    for f in cap33()["tabla"]:
        print("        {:.0f}  {:9.3f} {:9.3f} {:9.3f} {:9.3f}".format(*f))
    r = cap34()
    for nom, v in zip(METODOS34, r["val"]):
        print(f"Cap. 34  validación {nom:21s}", v.round(3))
    for nom, v in zip(METODOS34, r["prueba"]):
        print(f"         prueba     {nom:21s}", v.round(3))
    print("   elegido:", METODOS34[r["elegido"]], " D12 =", round(r["D12"], 4), " MASE =", r["mase"].round(3))


# ======================================================= cap. 30 (v0.19)
def potencia30(R=3000, n=240, phi=0.65, L=12, semilla=3013,
               medias=(0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)):
    """Rechazos de H0: μ = 0 con t i.i.d., HAC (L fijo) y normal con varianza conocida.

    AR(1) gaussiano con inicio estacionario; las mismas perturbaciones para cada media.
    """
    rng = np.random.default_rng(semilla)
    e = rng.normal(size=(R, n))
    e[:, 0] /= np.sqrt(1 - phi ** 2)                   # X_1 ~ N(0, 1/(1 − φ²))
    X = lfilter([1.0], [1.0, -phi], e, axis=1)
    k = np.arange(1, n)
    Rn = 1 + 2 * np.sum((1 - k / n) * phi ** k)
    se_or = np.sqrt(Rn / (1 - phi ** 2) / n)          # varianza finita exacta de la media
    tasas = {"t i.i.d.": [], "HAC": [], "oráculo": []}
    se_hac = se_hac_media(X, L)
    se_iid = X.std(axis=1, ddof=1) / np.sqrt(n)
    for mu in medias:
        m = (X + mu).mean(axis=1)
        tasas["t i.i.d."].append(100 * np.mean(2 * tdist.sf(np.abs(m / se_iid), n - 1) < .05))
        tasas["HAC"].append(100 * np.mean(2 * norm.sf(np.abs(m / se_hac)) < .05))
        tasas["oráculo"].append(100 * np.mean(2 * norm.sf(np.abs(m / se_or)) < .05))
    return dict(medias=np.array(medias), tasas={k: np.array(v) for k, v in tasas.items()},
                Rn=Rn, n_ef=n / Rn)

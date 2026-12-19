"""Parte IV: modelos AR, MA, ARMA, ARIMA y SARIMA implementados desde cero.

Convención del libro: polinomio AR con signo negativo, Φ(B) = 1 − φ1 B − …,
y polinomio MA con signo positivo, Θ(B) = 1 + θ1 B + …

Ajuste por suma de cuadrados condicional (CSS): las innovaciones se
recuperan con un filtro con estados iniciales cero y se descartan las
primeras B = 24 al evaluar el criterio. Es una aproximación didáctica, no la
verosimilitud exacta.

Ejecutar:  python modelos_arima.py      (imprime los resultados de los caps. 19–24)
"""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import chi2

B_INICIAL = 24          # innovaciones descartadas en el criterio CSS
LIM = 0.95              # cota individual de cada coeficiente dinámico


# ------------------------------------------------------------- polinomios
def polinomios(phi=(), theta=(), Phi=(), Theta=(), m=12):
    """Coeficientes en potencias ascendentes de B de Φ(B)Φs(B^m) y Θ(B)Θs(B^m)."""
    a = np.r_[1.0, -np.asarray(phi, float)]
    c = np.r_[1.0, np.asarray(theta, float)]
    As = np.zeros(m * len(Phi) + 1); As[0] = 1.0
    Cs = np.zeros(m * len(Theta) + 1); Cs[0] = 1.0
    for i, v in enumerate(Phi, 1):
        As[i * m] = -v
    for i, v in enumerate(Theta, 1):
        Cs[i * m] = v
    return np.convolve(a, As), np.convolve(c, Cs)


def innovaciones(x, mu, A, C):
    """e_t = Θ(B)^{-1} Φ(B) (x_t − μ), con estados iniciales cero."""
    return lfilter(A, C, np.asarray(x, float) - mu)


def psi(A, C, n):
    """Pesos de la representación MA(∞) de Θ(B)/Φ(B)."""
    imp = np.zeros(n); imp[0] = 1.0
    return lfilter(C, A, imp)


# ------------------------------------------------------------- ajuste CSS
def _desempacar(par, orden):
    p, q, P, Q = orden
    mu, r = par[0], par[1:]
    phi, r = r[:p], r[p:]
    theta, r = r[:q], r[q:]
    Phi, Theta = r[:P], r[P:P + Q]
    return mu, phi, theta, Phi, Theta


def ajustar_css(x, orden, m=12):
    """orden = (p, q, P, Q). Devuelve un diccionario con parámetros e innovaciones."""
    x = np.asarray(x, float)
    k_din = sum(orden)

    def perdida(par):
        mu, phi, theta, Phi, Theta = _desempacar(par, orden)
        A, C = polinomios(phi, theta, Phi, Theta, m)
        e = innovaciones(x, mu, A, C)[B_INICIAL:]
        return e @ e

    mejores = []
    for ini in (0.0, 0.5, -0.5):
        x0 = np.r_[x.mean(), np.full(k_din, ini)]
        cotas = [(None, None)] + [(-LIM, LIM)] * k_din
        r = minimize(perdida, x0, method="L-BFGS-B", bounds=cotas)
        mejores.append((r.fun, r.x))
    S, par = min(mejores, key=lambda z: z[0])
    mu, phi, theta, Phi, Theta = _desempacar(par, orden)
    A, C = polinomios(phi, theta, Phi, Theta, m)
    e = innovaciones(x, mu, A, C)
    n = len(x) - B_INICIAL
    v = S / n
    m2l = n * (np.log(2 * np.pi * v) + 1)          # −2ℓ condicional
    k = k_din + 2                                   # dinámica + media + varianza
    return dict(orden=orden, mu=mu, phi=phi, theta=theta, Phi=Phi, Theta=Theta,
                A=A, C=C, e=e, sigma2=v, aic=m2l + 2 * k, bic=m2l + k * np.log(n))


def pronosticar(x, ajuste, h):
    """Pronóstico recursivo de h pasos: futuros reemplazados por predicciones,
    innovaciones futuras por cero."""
    A, C, mu = ajuste["A"], ajuste["C"], ajuste["mu"]
    xs = list(np.asarray(x, float) - mu)
    es = list(ajuste["e"])
    out = []
    for _ in range(h):
        v = -sum(A[j] * xs[-j] for j in range(1, len(A)))
        v += sum(C[j] * es[-j] for j in range(1, len(C)) if j <= len(es))
        xs.append(v); es.append(0.0); out.append(v + mu)
    return np.array(out)


# ------------------------------------------------------------- integración
def operador_diferencias(d=0, D=0, m=12):
    """G(B) = (1 − B)^d (1 − B^m)^D en potencias ascendentes."""
    G = np.array([1.0])
    for _ in range(d):
        G = np.convolve(G, [1.0, -1.0])
    for _ in range(D):
        s = np.zeros(m + 1); s[0], s[m] = 1.0, -1.0
        G = np.convolve(G, s)
    return G


def diferenciar(y, G):
    r = len(G) - 1
    y = np.asarray(y, float)
    return np.array([sum(G[j] * y[t - j] for j in range(r + 1)) for t in range(r, len(y))])


def integrar(y, w, G):
    """Y_{T+h} = W_{T+h} − Σ_{j≥1} g_j Ỹ_{T+h−j}; Ỹ es dato o pronóstico previo."""
    hist, out = list(np.asarray(y, float)), []
    for valor in w:
        nuevo = valor - sum(G[j] * hist[-j] for j in range(1, len(G)))
        hist.append(nuevo); out.append(nuevo)
    return np.array(out)


# ------------------------------------------------------------- diagnóstico
def acf(x, K):
    z = np.asarray(x, float) - np.mean(x)
    return np.array([z[k:] @ z[:len(z) - k] / (z @ z) for k in range(K + 1)])


def ljung_box(x, K, gl_usados=0):
    n = len(x)
    r = acf(x, K)[1:]
    Q = n * (n + 2) * np.sum(r * r / (n - np.arange(1, K + 1)))
    return Q, chi2.sf(Q, K - gl_usados)


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ------------------------------------------------------------- simulación
def simular_arma(n, mu, phi=(), theta=(), Phi=(), Theta=(), m=12, sigma=1.0,
                 semilla=0, quemado=300):
    rng = np.random.default_rng(semilla)
    A, C = polinomios(phi, theta, Phi, Theta, m)
    eps = rng.normal(0, sigma, n + quemado)
    return mu + lfilter(C, A, eps)[quemado:]


# ============================================================= laboratorios
def cap19():
    x = simular_arma(300, 20, phi=(0.65, -0.20), semilla=19)
    T, p = 280, 2
    X = np.column_stack([np.ones(T - p), x[1:T - 1], x[:T - 2]])
    b = np.linalg.lstsq(X, x[p:T], rcond=None)[0]
    A = np.r_[1.0, -b[1:]]
    media = b[0] / (1 - b[1:].sum())
    raices = np.roots(A[::-1])
    # pronóstico recursivo de 20 pasos
    hist = list(x[:T]); pred = []
    for _ in range(20):
        v = b[0] + b[1] * hist[-1] + b[2] * hist[-2]
        hist.append(v); pred.append(v)
    pred = np.array(pred)
    return dict(x=x, T=T, b=b, media=media, modulos=np.abs(raices), pred=pred,
                mae=mae(x[T:], pred), mae_ingenuo=mae(x[T:], np.repeat(x[T - 1], 20)))


def cap20():
    x = simular_arma(300, 10, theta=(0.65,), semilla=20)
    T = 280
    aj = ajustar_css(x[:T], (0, 1, 0, 0))
    pred = pronosticar(x[:T], aj, 20)
    return dict(x=x, T=T, aj=aj, pred=pred, mae=mae(x[T:], pred),
                mae_media=mae(x[T:], np.repeat(x[:T].mean(), 20)))


def serie21():
    return simular_arma(360, 30, phi=(0.65,), theta=(0.45,), semilla=21)


def cap21():
    x = serie21()
    T = 340
    aj = ajustar_css(x[:T], (1, 1, 0, 0))
    pred = pronosticar(x[:T], aj, 20)
    Q, pv = ljung_box(aj["e"][B_INICIAL:], 12, 2)
    return dict(x=x, T=T, aj=aj, pred=pred, mae=mae(x[T:], pred),
                mae_ingenuo=mae(x[T:], np.repeat(x[T - 1], 20)), Q=Q, p=pv)


def cap22():
    incrementos = simular_arma(300, 0.35, phi=(0.5,), theta=(0.3,), semilla=22)
    y = 100 + np.r_[0.0, np.cumsum(incrementos)][:300]     # nivel inicial 100
    T = 280
    z = np.diff(y[:T])
    aj = ajustar_css(z, (1, 1, 0, 0))
    w = pronosticar(z, aj, 20)
    pred = y[T - 1] + np.cumsum(w)
    deriva = (y[T - 1] - y[0]) / (T - 1)
    assert np.allclose(integrar(y[:T], np.diff(y)[T - 1:], operador_diferencias(1)), y[T:])
    return dict(y=y, T=T, aj=aj, pred=pred, mae=mae(y[T:], pred),
                mae_ingenuo=mae(y[T:], np.repeat(y[T - 1], 20)),
                mae_deriva=mae(y[T:], y[T - 1] + deriva * np.arange(1, 21)))


def cap23():
    x = serie21()
    tr, va = x[:300], x[300:330]
    nombres = {(0, 0, 0, 0): "Ruido blanco", (0, 1, 0, 0): "MA(1)",
               (1, 0, 0, 0): "AR(1)", (1, 1, 0, 0): "ARMA(1,1)"}
    filas = []
    for o, nom in nombres.items():
        aj = ajustar_css(tr, o)
        pred = pronosticar(tr, aj, 30)
        Q, pv = ljung_box(aj["e"][B_INICIAL:], 12, sum(o))
        filas.append(dict(nombre=nom, orden=o, mae_val=mae(va, pred),
                          aic=aj["aic"], bic=aj["bic"], p_lb=pv))
    ganador = min(filas, key=lambda f: f["mae_val"])
    aj = ajustar_css(x[:330], ganador["orden"])
    pred = pronosticar(x[:330], aj, 30)
    aj_tr = ajustar_css(tr, ganador["orden"])
    return dict(filas=filas, ganador=ganador["nombre"], mae_prueba=mae(x[330:], pred),
                mae_ingenuo=mae(x[330:], np.repeat(x[329], 30)), e=aj_tr["e"])


def serie24():
    n, m = 180, 12
    w = simular_arma(n - m, 0.0, phi=(0.55,), Theta=(0.6,), m=m, semilla=24)
    y = np.zeros(n)
    y[:m] = 75 + 8 * np.sin(2 * np.pi * np.arange(m) / m)   # perfil inicial
    for t in range(m, n):
        y[t] = y[t - m] + w[t - m]
    # comprobación algebraica: diferenciar la serie integrada recupera W
    assert np.allclose(diferenciar(y, operador_diferencias(0, 1, m)), w)
    G2 = operador_diferencias(1, 1, m)
    assert np.allclose(integrar(y[:100], diferenciar(y, G2)[100 - len(G2) + 1:], G2), y[100:])
    return y


def cap24():
    y, m = serie24(), 12
    G = operador_diferencias(0, 1, m)
    candidatos = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1), (1, 0, 0, 1), (1, 0, 1, 0), (1, 1, 0, 1)]
    filas = []
    for o in candidatos:
        w = diferenciar(y[:144], G)
        aj = ajustar_css(w, o, m)
        pred = integrar(y[:144], pronosticar(w, aj, 12), G)
        filas.append(dict(orden=o, mae_val=mae(y[144:156], pred)))
    ganador = min(filas, key=lambda f: f["mae_val"])["orden"]
    w = diferenciar(y[:156], G)
    aj = ajustar_css(w, ganador, m)
    pred = integrar(y[:156], pronosticar(w, aj, 24), G)
    estacional = np.r_[y[144:156], y[144:156]]
    # AR(1) en niveles (contraste deliberadamente mal especificado)
    ar = pronosticar(y[:156], ajustar_css(y[:156], (1, 0, 0, 0)), 24)
    prueba = y[156:]
    tabla = {"SARIMA seleccionado": pred, "Ingenuo estacional": estacional, "AR(1) en nivel": ar}
    return dict(y=y, filas=filas, ganador=ganador, aj=aj, pron=tabla,
                metricas={k: (mae(prueba, v), rmse(prueba, v)) for k, v in tabla.items()})


def texto_orden(o):
    p, q, P, Q = o
    return f"({p},0,{q})({P},1,{Q})12"


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    r = cap19()
    print("Cap. 19  c, phi1, phi2 =", r["b"].round(4), "| media", round(r["media"], 3),
          "| |raíces|", r["modulos"].round(3), "| MAE AR", round(r["mae"], 3),
          "| MAE ingenuo", round(r["mae_ingenuo"], 3))
    r = cap20()
    print("Cap. 20  mu, theta =", round(r["aj"]["mu"], 4), r["aj"]["theta"].round(4),
          "| MAE", round(r["mae"], 3), "| MAE media", round(r["mae_media"], 3))
    r = cap21()
    a = r["aj"]
    print("Cap. 21  mu, phi, theta =", round(a["mu"], 4), a["phi"].round(4), a["theta"].round(4),
          "| MAE", round(r["mae"], 3), "| MAE ingenuo", round(r["mae_ingenuo"], 3),
          "| LB Q", round(r["Q"], 4), "p", round(r["p"], 4))
    r = cap22()
    a = r["aj"]
    print("Cap. 22  mu_W, phi, theta =", round(a["mu"], 4), a["phi"].round(4), a["theta"].round(4),
          "| MAE", round(r["mae"], 3), "| ingenuo", round(r["mae_ingenuo"], 3),
          "| deriva", round(r["mae_deriva"], 3))
    r = cap23()
    for f in r["filas"]:
        print(f"Cap. 23  {f['nombre']:13s} MAE val {f['mae_val']:.3f}  AIC {f['aic']:.3f}  "
              f"BIC {f['bic']:.3f}  p LB {f['p_lb']:.4f}")
    print("Cap. 23  ganador", r["ganador"], "| MAE prueba", round(r["mae_prueba"], 3),
          "| ingenuo", round(r["mae_ingenuo"], 3))
    r = cap24()
    for f in r["filas"]:
        print("Cap. 24 ", texto_orden(f["orden"]), "MAE val", round(f["mae_val"], 3))
    a = r["aj"]
    print("Cap. 24  ganador", texto_orden(r["ganador"]), "| phi", a["phi"].round(4),
          "| Theta", a["Theta"].round(4), "| Phi", a["Phi"].round(4))
    for k, (ma, rm) in r["metricas"].items():
        print(f"Cap. 24  {k:20s} MAE {ma:.3f}  RMSE {rm:.3f}")


# ======================================================= cap. 24 (v0.19)
def origenes24(semilla=2411, n=204, m=12):
    """Segunda simulación: D = 1, φ = 0.4, Φ1 = 0.5; cuatro orígenes no solapados.

    Órdenes SARIMA y parámetros de Holt-Winters se eligen con 144 + 12 meses y se
    congelan; los coeficientes SARIMA se reestiman con la historia de cada origen.
    """
    import sys as _s, pathlib as _p
    from itertools import product
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1] / "parte3"))
    from metodos_clasicos import holt_winters
    w = simular_arma(n - m, 0.0, phi=(0.4,), Phi=(0.5,), m=m, semilla=semilla)
    y = np.zeros(n)
    y[:m] = 75 + 8 * np.sin(2 * np.pi * np.arange(m) / m)
    for t in range(m, n):
        y[t] = y[t - m] + w[t - m]
    G = operador_diferencias(0, 1, m)

    def sarima(hist, orden, h=12):
        wd = diferenciar(hist, G)
        return integrar(hist, pronosticar(wd, ajustar_css(wd, orden, m), h), G)

    candidatos = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1), (1, 0, 1, 0), (1, 0, 0, 1), (0, 0, 1, 0)]
    val = {o: mae(y[144:156], sarima(y[:144], o)) for o in candidatos}
    orden = min(val, key=val.get)
    rejilla = list(product((.1, .2, .5, .8), (.01, .1, .3), (.1, .3, .6)))
    vhw = {p: mae(y[144:156], holt_winters(y[:144], 12, *p, m=m)) for p in rejilla}
    phw = min(vhw, key=vhw.get)
    origenes = (156, 168, 180, 192)
    err = {k: np.zeros((4, 12)) for k in ("SARIMA", "HW", "Estacional")}
    for i, o in enumerate(origenes):
        real = y[o:o + 12]
        err["SARIMA"][i] = np.abs(real - sarima(y[:o], orden))
        err["HW"][i] = np.abs(real - holt_winters(y[:o], 12, *phw, m=m))
        err["Estacional"][i] = np.abs(real - y[o - 12:o])
    # referencia: el orden del generador, (1,0,0)(1,1,0)12, también congelado
    verdadero = float(np.mean([np.abs(y[o:o + 12] - sarima(y[:o], (1, 0, 1, 0))) for o in origenes]))
    return dict(verdadero=verdadero, y=y, orden=orden, val=val, phw=phw, origenes=origenes,
                por_mes={k: v.mean(axis=0) for k, v in err.items()},
                total={k: float(v.mean()) for k, v in err.items()})

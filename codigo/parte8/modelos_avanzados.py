"""CNN causal dilatada, atención temporal y transferencia (caps. 55–57), en NumPy.

Mismo protocolo que redes_numpy.py: serie con ciclos de 24 y 7 (semilla 54), escala con
los índices 0–479, objetivos desde 48, validación 480–599 y prueba 600–719. Las redes se
entrenan con Adam a lote completo y se conservan los pesos de menor MAE de validación.
"""
import time
import numpy as np
import redes_numpy as R


# ------------------------------------------------------------------ utilidades
def adam(p, grad_fn, pasos, lr=0.01, evalua=None):
    m = {k: np.zeros_like(v) for k, v in p.items()}; s = {k: np.zeros_like(v) for k, v in p.items()}
    mejor, pm, ep_m, hist = np.inf, None, 0, []
    for t in range(1, pasos + 1):
        g = grad_fn(p)
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]; s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(s[k] / (1 - 0.999 ** t)) + 1e-8)
        v = evalua(p); hist.append(v)
        if v < mejor:
            mejor, pm, ep_m = v, {k: x.copy() for k, x in p.items()}, t
    return pm, dict(mae_val=mejor, epoca=ep_m, historia=np.array(hist))


def grad_check(fun, p, semilla=0, eps=1e-6):
    """Error absoluto entre derivada direccional analítica y diferencia central."""
    rng = np.random.default_rng(semilla)
    dirn = {k: rng.normal(size=v.shape) for k, v in p.items()}
    _, g = fun(p)
    ana = sum(np.sum(g[k] * dirn[k]) for k in p)
    mas = {k: p[k] + eps * dirn[k] for k in p}; menos = {k: p[k] - eps * dirn[k] for k in p}
    return abs(ana - (fun(mas)[0] - fun(menos)[0]) / (2 * eps))


def mae_orig(d, pred, m):
    return float(np.mean(np.abs((pred - d["Y"][m]) * d["sd"])))


# ------------------------------------------------------------------ cap. 55: CNN causal
def cnn_iniciar(C=12, K=3, semilla=54, residual=False):
    rng = np.random.default_rng(semilla)
    U = lambda *s, fan: rng.uniform(-1, 1, s) / np.sqrt(fan)
    p = dict(W=U(K, C, fan=K), b=U(C, fan=K), U=U(K, C, C, fan=K * C), c=U(C, fan=K * C),
             v=U(C, fan=C), a=U(1, fan=C))
    if residual:
        p["P"] = U(K, C, fan=K)                         # proyección residual de las entradas de la capa 1
    return p


def cnn_parametros(p):
    return int(sum(v.size for v in p.values()))


def cnn_adelante(p, X, dil=(1, 4)):
    B, L = X.shape; K = p["W"].shape[0]
    pos = L - 1 - dil[1] * np.arange(K)                   # posiciones de la capa 1 que usa la salida
    idx = pos[:, None] - dil[0] * np.arange(K)[None, :]
    Z = X[:, idx]                                          # (B, K, K): (posición j, toma i)
    h = np.tanh(Z @ p["W"] + p["b"])                       # (B, K, C)
    pre = np.einsum("bjh,jhk->bk", h, p["U"]) + p["c"]
    if "P" in p:                                           # atajo lineal: entrada actual proyectada
        pre = pre + Z[:, 0, :] @ p["P"]
    g = np.tanh(pre)
    return g @ p["v"] + p["a"][0], (Z, h, g)


def cnn_perdida(p, X, Y, dil=(1, 4)):
    yh, (Z, h, g) = cnn_adelante(p, X, dil)
    e = (yh - Y) / len(Y)
    gr = dict(v=g.T @ e, a=np.array([e.sum()]))
    dpre = np.outer(e, p["v"]) * (1 - g ** 2)
    gr["U"] = np.einsum("bjh,bk->jhk", h, dpre); gr["c"] = dpre.sum(0)
    if "P" in p:
        gr["P"] = Z[:, 0, :].T @ dpre
    dz1 = np.einsum("bk,jhk->bjh", dpre, p["U"]) * (1 - h ** 2)
    gr["W"] = np.einsum("bji,bjh->ih", Z, dz1); gr["b"] = dz1.sum((0, 1))
    return 0.5 * np.mean((yh - Y) ** 2), gr


def campo_receptivo(K, dil):
    return 1 + sum((K - 1) * d for d in dil)


def soporte(K, dil):
    s = {0}
    for d in dil:
        s = {a + i * d for a in s for i in range(K)}
    return sorted(s)


def cnn_entrenar(d, dil=(1, 4), pasos=180, semilla=54, residual=False):
    p = cnn_iniciar(semilla=semilla, residual=residual)
    Xtr, Ytr = d["X"][d["tr"]], d["Y"][d["tr"]]
    Xva = d["X"][d["va"]]
    return adam(p, lambda q: cnn_perdida(q, Xtr, Ytr, dil)[1], pasos,
                evalua=lambda q: mae_orig(d, cnn_adelante(q, Xva, dil)[0], d["va"]))


def cnn_laboratorio(semilla=54, dil=(1, 4), residual=False):
    d = R.preparar(R.serie(), 24)
    t0 = time.perf_counter()
    p, info = cnn_entrenar(d, dil, semilla=semilla, residual=residual)
    dt = time.perf_counter() - t0
    pred = cnn_adelante(p, d["X"][d["te"]], dil)[0]
    return dict(d=d, p=p, mae=mae_orig(d, pred, d["te"]), pred=pred * d["sd"] + d["mu"],
                n_par=cnn_parametros(p), segundos=dt, **info)


# ------------------------------------------------------------------ cap. 56: atención
def tokens(d, codif="fase"):
    """Token = (valor, rezago relativo, seno y coseno de la fase del ciclo de 24)."""
    X, idx = d["X"], d["idx"]
    B, L = X.shape
    rel = np.broadcast_to((np.arange(L) - (L - 1)) / L, (B, L))
    t = idx[:, None] - L + np.arange(L)[None, :]
    if codif == "fase":
        s, c = np.sin(2 * np.pi * t / 24), np.cos(2 * np.pi * t / 24)
    elif codif == "ninguna":
        rel = np.zeros_like(rel); s = c = np.zeros((B, L))
    else:                                                  # sólo rezago relativo
        s = c = np.zeros((B, L))
    return np.stack([X, rel, s, c], axis=-1)


def att_iniciar(F=4, dk=8, H=1, semilla=54):
    rng = np.random.default_rng(semilla)
    U = lambda *s, fan: rng.uniform(-1, 1, s) / np.sqrt(fan)
    return dict(Q=U(F, dk, fan=F), K=U(F, dk, fan=F), V=U(F, dk, fan=F), w=U(dk, H, fan=dk),
                skip=U(F, H, fan=F), a=np.zeros(H))


def att_adelante(p, T):
    last = T[:, -1]; d = p["Q"].shape[1]
    q = last @ p["Q"]; k = T @ p["K"]; v = T @ p["V"]
    sc = np.einsum("bld,bd->bl", k, q) / np.sqrt(d)
    u = np.exp(sc - sc.max(-1, keepdims=True)); A = u / u.sum(-1, keepdims=True)
    h = np.einsum("bl,bld->bd", A, v)
    return h @ p["w"] + last @ p["skip"] + p["a"], (last, q, k, v, A, h)


def att_perdida(p, T, Y):
    """Y de forma (B, H); J = MSE/2 promediado."""
    yh, (last, q, k, v, A, h) = att_adelante(p, T)
    d = p["Q"].shape[1]
    e = (yh - Y) / Y.size
    gr = dict(w=h.T @ e, skip=last.T @ e, a=e.sum(0))
    dh = e @ p["w"].T
    gr["V"] = np.einsum("bli,bl,bd->id", T, A, dh)
    bvals = np.einsum("bld,bd->bl", v, dh)
    ds = A * (bvals - np.sum(A * bvals, -1, keepdims=True))
    dq = np.einsum("bl,bld->bd", ds, k) / np.sqrt(d)
    gr["Q"] = last.T @ dq
    gr["K"] = np.einsum("bli,bl,bd->id", T, ds, q) / np.sqrt(d)
    return 0.5 * np.mean((yh - Y) ** 2), gr


def objetivos_h(d, H):
    """Objetivos y_{t}, …, y_{t+H-1} estandarizados (relleno con NaN al final)."""
    z = (d["y"] - d["mu"]) / d["sd"]
    return np.stack([np.r_[z, np.full(H, np.nan)][d["idx"] + h] for h in range(H)], 1)


def att_entrenar(d, pasos=250, semilla=54, codif="fase", H=1):
    T = tokens(d, codif); Yh = objetivos_h(d, H)
    tr = d["tr"] & (d["idx"] + H - 1 < 480); va = d["va"] & (d["idx"] + H - 1 < 600)
    p = att_iniciar(H=H, semilla=semilla)
    ev = lambda q: float(np.mean(np.abs((att_adelante(q, T[va])[0] - Yh[va]) * d["sd"])))
    return adam(p, lambda q: att_perdida(q, T[tr], Yh[tr])[1], pasos, evalua=ev)


def att_laboratorio(semilla=54, codif="fase", pasos=250):
    d = R.preparar(R.serie(), 24)
    p, info = att_entrenar(d, pasos, semilla, codif)
    T = tokens(d, codif)
    pred, cache = att_adelante(p, T[d["te"]])
    return dict(d=d, p=p, mae=mae_orig(d, pred[:, 0], d["te"]), pred=pred[:, 0] * d["sd"] + d["mu"],
                A=cache[4], n_par=cnn_parametros(p), **info)


# ------------------------------------------------------------------ cap. 57: transferencia
def tarea(rng, periodo, n=180, cambio=False):
    t = np.arange(n)
    e = np.zeros(n); u = rng.normal(0, 0.3, n)
    for i in range(1, n):
        e[i] = 0.5 * e[i - 1] + u[i]
    nivel, esc, fase = rng.uniform(-5, 5), rng.uniform(0.5, 3), rng.uniform(0, 2 * np.pi)
    y = nivel + esc * (np.sin(2 * np.pi * t / periodo + fase) + e)
    if cambio:                                     # dominio distinto: tendencia y ruido mayor
        y = y + esc * (0.02 * t + rng.normal(0, 0.6, n))
    return y


def ventanas_tarea(z, L=12, desde=12, hasta=None):
    hasta = len(z) if hasta is None else hasta
    idx = np.arange(max(desde, L), hasta)
    return np.column_stack([np.ones(len(idx)), np.stack([z[i - L:i] for i in idx])]), z[idx], idx


def ridge_ancla(X, y, alpha, prior):
    Rm = np.eye(X.shape[1]); Rm[0, 0] = 0
    return np.linalg.solve(X.T @ X + alpha * Rm, X.T @ y + alpha * Rm @ prior)


def transferencia(semilla=57, prefijo=48, alpha=10.0, n_fuente=60, n_obj=12, cambio=False):
    rng = np.random.default_rng(semilla)
    Xs, ys = [], []
    for _ in range(n_fuente):
        y = tarea(rng, rng.choice([8, 12, 16, 24]))
        z = (y - y.mean()) / y.std()
        X, Y, _ = ventanas_tarea(z); Xs.append(X); ys.append(Y)
    X, Y = np.vstack(Xs), np.concatenate(ys)
    w0 = ridge_ancla(X, Y, 1.0, np.zeros(X.shape[1]))
    res = {k: [] for k in ("Transferencia congelada", "Adaptación hacia pesos fuente", "Ridge local", "Persistencia")}
    ejemplo = None
    for j in range(n_obj):
        y = tarea(rng, rng.choice([10, 12, 18]), cambio=cambio)
        mu, sd = y[:prefijo].mean(), y[:prefijo].std()
        z = (y - mu) / sd
        Xp, Yp, _ = ventanas_tarea(z, hasta=prefijo)
        Xt, Yt, it = ventanas_tarea(z, desde=max(48, prefijo))   # nunca evalúa dentro del prefijo
        pesos = {"Transferencia congelada": w0,
                 "Adaptación hacia pesos fuente": ridge_ancla(Xp, Yp, alpha, w0),
                 "Ridge local": ridge_ancla(Xp, Yp, alpha, np.zeros_like(w0))}
        for k, w in pesos.items():
            res[k].append(np.mean(np.abs(Yt - Xt @ w)))      # en unidades de la escala del prefijo
        res["Persistencia"].append(np.mean(np.abs(Yt - Xt[:, -1])))
        if j == n_obj - 1:
            ejemplo = dict(t=it, y=y[it], pred=(Xt @ pesos["Adaptación hacia pesos fuente"]) * sd + mu)
    return {k: np.array(v) for k, v in res.items()}, ejemplo


if __name__ == "__main__":
    d = R.preparar(R.serie(), 24)
    Xs, Ys = d["X"][:16], d["Y"][:16]
    print("gradiente CNN", f"{grad_check(lambda q: cnn_perdida(q, Xs, Ys), cnn_iniciar()):.2e}")
    T = tokens(d)[:16]
    print("gradiente atención", f"{grad_check(lambda q: att_perdida(q, T, d['Y'][:16, None]), att_iniciar()):.2e}")
    r = cnn_laboratorio()
    print(f"CNN  param {r['n_par']}  época {r['epoca']}  MAE val {r['mae_val']:.4f}  MAE prueba {r['mae']:.4f}  "
          f"R = {campo_receptivo(3, (1, 4))}")
    a = att_laboratorio()
    print(f"ATT  param {a['n_par']}  época {a['epoca']}  MAE val {a['mae_val']:.4f}  MAE prueba {a['mae']:.4f}  "
          f"filas de A suman 1: {np.allclose(a['A'].sum(1), 1)}")
    res, _ = transferencia()
    for k, v in res.items():
        print(f"{k:31s} {v.mean():.4f}")

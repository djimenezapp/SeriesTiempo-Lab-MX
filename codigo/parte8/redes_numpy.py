"""Redes neuronales para series de tiempo con NumPy y gradientes explícitos (caps. 51–54).

MLP, RNN de Elman, LSTM y GRU con retropropagación escrita a mano, Adam, recorte de
norma y selección de pesos por MSE de validación. No usa diferenciación automática.

Protocolo común:
* 720 observaciones sintéticas con ciclos de 24 y 7 pasos y ruido N(0, 0.2²), semilla 54.
* Escala (media y desviación) estimada sólo con los índices 0–479.
* Objetivos desde el índice 48 (comparables para ventanas de 12, 24 y 48); entrenamiento
  < 480, validación 480–599 y prueba 600–719. Cada ventana usa observaciones reales
  anteriores al objetivo: evaluación a un paso con actualización.
"""
import numpy as np

CORTE_VAL, CORTE_PRUEBA, INICIO = 480, 600, 48


# ----------------------------------------------------------------- datos
def serie(n=720, semilla=54, ruido=0.2):
    rng = np.random.default_rng(semilla)
    t = np.arange(n)
    return np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, ruido, n)


def serie_ar36(n=720, semilla=53, phi=0.85, ruido=0.2):
    """y_t = 0.85 y_{t-36} + e_t con inicio aleatorio (dependencia de largo alcance)."""
    rng = np.random.default_rng(semilla)
    y = np.zeros(n)
    y[:36] = rng.normal(0, ruido / np.sqrt(1 - phi ** 2), 36)
    e = rng.normal(0, ruido, n)
    for t in range(36, n):
        y[t] = phi * y[t - 36] + e[t]
    return y


def ventanas(y, L, inicio=INICIO):
    """Matriz (N, L) de ventanas y_{t-L..t-1}, objetivos y_t e índices t."""
    idx = np.arange(max(inicio, L), len(y))
    X = np.stack([y[t - L:t] for t in idx])
    return X, y[idx], idx


def preparar(y, L):
    mu, sd = y[:CORTE_VAL].mean(), y[:CORTE_VAL].std()
    z = (y - mu) / sd
    X, Y, idx = ventanas(z, L)
    tr, va, te = idx < CORTE_VAL, (idx >= CORTE_VAL) & (idx < CORTE_PRUEBA), idx >= CORTE_PRUEBA
    return dict(X=X, Y=Y, idx=idx, tr=tr, va=va, te=te, mu=mu, sd=sd, y=y)


sig = lambda a: 1.0 / (1.0 + np.exp(-a))


# ----------------------------------------------------------------- modelos
def iniciar(tipo, L, H, semilla):
    """Uniforme(±1/√fan) como en PyTorch; un sesgo por compuerta."""
    rng = np.random.default_rng(semilla)
    U = lambda *s, fan: rng.uniform(-1, 1, s) / np.sqrt(fan)
    if tipo == "mlp":
        return dict(W=U(H, L, fan=L), b=U(H, fan=L), v=U(H, fan=H), c=U(1, fan=H))
    k = {"rnn": 1, "lstm": 4, "gru": 3}[tipo]
    return dict(Wx=U(k * H, fan=H), Wh=U(k * H, H, fan=H), b=U(k * H, fan=H),
                v=U(H, fan=H), c=U(1, fan=H))


def n_parametros(p):
    return int(sum(v.size for v in p.values()))


def adelante(tipo, p, X):
    """Devuelve predicciones (N,) y la caché para el retroceso."""
    N, L = X.shape
    if tipo == "mlp":
        h = np.tanh(X @ p["W"].T + p["b"])
        return h @ p["v"] + p["c"][0], dict(h=h)
    H = p["v"].size
    h = np.zeros((N, H)); c = np.zeros((N, H)); cache = []
    for t in range(L):
        x = X[:, t:t + 1]
        if tipo == "rnn":
            hn = np.tanh(x * p["Wx"] + h @ p["Wh"].T + p["b"])
            cache.append((h, hn)); h = hn
        elif tipo == "lstm":
            a = x * p["Wx"] + h @ p["Wh"].T + p["b"]
            i, f, o, g = sig(a[:, :H]), sig(a[:, H:2 * H]), sig(a[:, 2 * H:3 * H]), np.tanh(a[:, 3 * H:])
            cn = f * c + i * g; hn = o * np.tanh(cn)
            cache.append((h, c, i, f, o, g, cn)); h, c = hn, cn
        else:                                              # GRU: reinicio antes de la matriz
            Wx, Wh, b = p["Wx"], p["Wh"], p["b"]
            ar = x * Wx[:2 * H] + h @ Wh[:2 * H].T + b[:2 * H]
            r, z = sig(ar[:, :H]), sig(ar[:, H:])
            rh = r * h
            n = np.tanh(x * Wx[2 * H:] + rh @ Wh[2 * H:].T + b[2 * H:])
            hn = (1 - z) * n + z * h
            cache.append((h, r, z, n, rh)); h = hn
    return h @ p["v"] + p["c"][0], dict(seq=cache, h=h)


def atras(tipo, p, X, cache, dy):
    """Gradientes de J con dJ/dŷ = dy (N,)."""
    g = {k: np.zeros_like(v) for k, v in p.items()}
    hT = cache["h"]
    g["v"] = hT.T @ dy; g["c"] = np.array([dy.sum()])
    dh = np.outer(dy, p["v"])
    if tipo == "mlp":
        da = dh * (1 - hT ** 2)
        g["W"] = da.T @ X; g["b"] = da.sum(0)
        return g
    H = p["v"].size; N, L = X.shape
    dc = np.zeros((N, H))
    for t in range(L - 1, -1, -1):
        x = X[:, t:t + 1]
        if tipo == "rnn":
            hp, hn = cache["seq"][t]
            da = dh * (1 - hn ** 2)
            g["Wx"] += (da * x).sum(0); g["Wh"] += da.T @ hp; g["b"] += da.sum(0)
            dh = da @ p["Wh"]
        elif tipo == "lstm":
            hp, cp, i, f, o, gg, cn = cache["seq"][t]
            tc = np.tanh(cn)
            do = dh * tc
            dc = dc + dh * o * (1 - tc ** 2)
            di, df, dg = dc * gg, dc * cp, dc * i
            da = np.hstack([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - gg ** 2)])
            g["Wx"] += (da * x).sum(0); g["Wh"] += da.T @ hp; g["b"] += da.sum(0)
            dh = da @ p["Wh"]; dc = dc * f
        else:
            hp, r, z, n, rh = cache["seq"][t]
            dn = dh * (1 - z); dz = dh * (hp - n); dhp = dh * z
            dan = dn * (1 - n ** 2)
            drh = dan @ p["Wh"][2 * H:]
            dr = drh * hp; dhp = dhp + drh * r
            dar = np.hstack([dr * r * (1 - r), dz * z * (1 - z)])
            da = np.hstack([dar, dan])
            g["Wx"] += (da * x).sum(0); g["b"] += da.sum(0)
            g["Wh"][:2 * H] += dar.T @ hp; g["Wh"][2 * H:] += dan.T @ rh
            dh = dhp + dar @ p["Wh"][:2 * H]
    return g


def perdida_y_gradiente(tipo, p, X, Y):
    """J = MSE/2 (media) y su gradiente."""
    yh, cache = adelante(tipo, p, X)
    e = yh - Y
    return 0.5 * np.mean(e ** 2), atras(tipo, p, X, cache, e / len(Y))


def comprobar_gradiente(tipo, L=5, H=3, N=4, eps=1e-5, semilla=0):
    """Máximo error relativo entre el gradiente analítico y diferencias centrales."""
    rng = np.random.default_rng(semilla)
    X, Y = rng.normal(size=(N, L)), rng.normal(size=N)
    p = iniciar(tipo, L, H, semilla)
    _, g = perdida_y_gradiente(tipo, p, X, Y)
    peor = 0.0
    for k in p:
        it = np.nditer(p[k], flags=["multi_index"])
        for _ in it:
            j = it.multi_index; old = p[k][j]
            p[k][j] = old + eps; jp, _ = perdida_y_gradiente(tipo, p, X, Y)
            p[k][j] = old - eps; jm, _ = perdida_y_gradiente(tipo, p, X, Y)
            p[k][j] = old
            num = (jp - jm) / (2 * eps)
            peor = max(peor, abs(num - g[k][j]) / max(1e-8, abs(num) + abs(g[k][j])))
    return peor


# ----------------------------------------------------------------- entrenamiento
def entrenar(tipo, d, H=16, epocas=100, lr=0.01, lote=108, recorte=5.0, semilla=54):
    """Adam con lotes cronológicos; conserva los pesos de menor MSE de validación."""
    p = iniciar(tipo, d["X"].shape[1], H, semilla)
    m = {k: np.zeros_like(v) for k, v in p.items()}; s = {k: np.zeros_like(v) for k, v in p.items()}
    Xtr, Ytr = d["X"][d["tr"]], d["Y"][d["tr"]]
    Xva, Yva = d["X"][d["va"]], d["Y"][d["va"]]
    mejor, pm, paso, hist = np.inf, None, 0, []
    for ep in range(epocas):
        for a in range(0, len(Ytr), lote):
            _, g = perdida_y_gradiente(tipo, p, Xtr[a:a + lote], Ytr[a:a + lote])
            norma = np.sqrt(sum(np.sum(v ** 2) for v in g.values()))
            if norma > recorte:
                g = {k: v * recorte / norma for k, v in g.items()}
            paso += 1
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]; s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
                p[k] -= lr * (m[k] / (1 - 0.9 ** paso)) / (np.sqrt(s[k] / (1 - 0.999 ** paso)) + 1e-8)
        mse = float(np.mean((adelante(tipo, p, Xva)[0] - Yva) ** 2))
        hist.append(mse)
        if mse < mejor:
            mejor, pm, ep_mejor = mse, {k: v.copy() for k, v in p.items()}, ep + 1
    return pm, dict(mse_val=mejor, epoca=ep_mejor, historia=np.array(hist))


def evaluar(tipo, p, d, bloque="te"):
    """MAE en unidades originales sobre el bloque indicado."""
    m = d[bloque]
    pred = adelante(tipo, p, d["X"][m])[0] * d["sd"] + d["mu"]
    obs = d["Y"][m] * d["sd"] + d["mu"]
    return float(np.mean(np.abs(obs - pred))), pred, obs


def ingenuo24(d, bloque="te"):
    t = d["idx"][d[bloque]]
    return float(np.mean(np.abs(d["y"][t] - d["y"][t - 24])))


def recursivo(tipo, p, d, origen=599, h=24):
    """Pronóstico de origen fijo: cada predicción entra como dato a la siguiente."""
    z = (d["y"] - d["mu"]) / d["sd"]
    L = d["X"].shape[1]
    hist = list(z[origen - L + 1:origen + 1]); out = []
    for _ in range(h):
        v = adelante(tipo, p, np.array(hist[-L:])[None, :])[0][0]
        out.append(v); hist.append(v)
    return np.array(out) * d["sd"] + d["mu"]


def laboratorio(tipo, L=24, H=16, epocas=100, semilla=54):
    d = preparar(serie(), L)
    p, info = entrenar(tipo, d, H=H, epocas=epocas, semilla=semilla)
    m, pred, obs = evaluar(tipo, p, d)
    return dict(d=d, p=p, mae=m, pred=pred, obs=obs, ingenuo=ingenuo24(d), n_par=n_parametros(p), **info)


if __name__ == "__main__":
    for tipo in ("mlp", "rnn", "lstm", "gru"):
        print(f"gradiente {tipo}: error relativo máximo {comprobar_gradiente(tipo):.2e}")
    for tipo in ("mlp", "rnn", "lstm", "gru"):
        r = laboratorio(tipo)
        print(f"{tipo.upper():4s} param {r['n_par']:4d}  época {r['epoca']:3d}  MSE val {r['mse_val']:.5f}  "
              f"MAE prueba {r['mae']:.4f}  ingenuo {r['ingenuo']:.4f}")

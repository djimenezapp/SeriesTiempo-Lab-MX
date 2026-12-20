"""Laboratorios de la Parte X (capítulos 63–67): proyectos integradores con datos sintéticos.
Ningún resultado de este archivo procede de datos oficiales del STC, la DGE, la SEDEMA o Banxico."""
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from sklearn.linear_model import PoissonRegressor, Ridge


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


# ------------------------------------------------------------------ cap. 63: afluencia
UNIDADES63 = ("A", "B", "C")


def simular63(T=560, semilla=63, cada=41, factor=1.30, fase=40):
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range("2024-01-01", periods=T, freq="D")
    t = np.arange(T); dow = fechas.dayofweek.to_numpy()
    base = np.array([18_000, 34_000, 51_000])
    semana = np.array([1.00, 1.01, 1.01, 1.02, 1.04, 0.72, 0.52])[dow]
    evento = ((t % cada) == fase).astype(float)
    u = np.zeros((T, 3))
    for i in range(1, T):
        u[i] = 0.6 * u[i - 1] + rng.normal(0, 0.035, 3)
    nivel = base[None, :] * (1 + 0.00025 * t)[:, None] * semana[:, None]
    y = np.round(nivel * (1 + (factor - 1) * evento)[:, None] * np.exp(u))
    return fechas, y, evento, dow


def disenar63(y, evento, dow, calendario=True, corte=350):
    T, M = y.shape
    escala = y[:corte].mean(0)
    z = y / escala
    ids = np.arange(7, T)
    br = lambda v: np.broadcast_to(np.asarray(v)[:, None], (len(ids), M))
    cols = [z[ids - 1], z[ids - 7], br(ids / T)]
    if calendario:
        cols.append(br(evento[ids]))
        cols += [br((dow[ids] == d).astype(float)) for d in range(1, 7)]
    cols += [np.broadcast_to((np.arange(M) == m).astype(float), (len(ids), M)) for m in range(M)]
    return ids, np.stack(cols, axis=-1), z[ids], escala


def laboratorio63(semilla=63, calendario=True, alphas=(0.1, 1, 10, 100), **kw):
    fechas, y, evento, dow = simular63(semilla=semilla, **kw)
    ids, X, Z, escala = disenar63(y, evento, dow, calendario)
    tr, va, te = ids < 350, (ids >= 350) & (ids < 450), ids >= 450
    F = X.shape[-1]
    val = {}
    for a in alphas:
        m = Ridge(alpha=a).fit(X[tr].reshape(-1, F), Z[tr].ravel())
        p = np.maximum(0, m.predict(X[va].reshape(-1, F)).reshape(-1, 3) * escala)
        val[a] = mae(p, y[ids[va]])
    a = min(val, key=val.get)
    m = Ridge(alpha=a).fit(X[tr].reshape(-1, F), Z[tr].ravel())
    p = np.maximum(0, m.predict(X[te].reshape(-1, F)).reshape(-1, 3) * escala)
    obs, ing = y[ids[te]], y[ids[te] - 7]
    return dict(fechas=fechas, y=y, ids=ids, te=te, pred=p, alpha=a, val=val,
                mae_unidad=np.abs(p - obs).mean(0), mae_ing=np.abs(ing - obs).mean(0),
                mae_suma=mae(p.sum(1), obs.sum(1)), mae_suma_ing=mae(ing.sum(1), obs.sum(1)))


# ------------------------------------------------------------------ cap. 64: SEIRD
N64, SIG64, GAM64, MU64 = 100_000, 0.2, 0.1, 0.01
Z0_64 = (99_985, 10, 5, 0, 0)


def seird(z, beta, N=N64, sig=SIG64, gam=GAM64, mu=MU64):
    S, E, I, R, D = z
    a = beta * S * I / N
    return np.array([-a, a - sig * E, sig * E - (gam + mu) * I, gam * I, mu * I])


def tramo64(beta, z0, a, b, sig=SIG64):
    out = solve_ivp(lambda t, z: seird(z, beta, sig=sig), (a, b), z0, t_eval=np.arange(a, b + 1),
                    rtol=1e-9, atol=1e-8, max_step=1)
    assert out.success
    return out.y.T


def escenario64(beta1=0.30, beta2=0.30, cambio=45, T=500, sig=SIG64):
    A = tramo64(beta1, Z0_64, 0, cambio, sig)
    B = tramo64(beta2, A[-1], cambio, T, sig)
    return np.vstack([A, B[1:]])


def euler64(beta, paso, T=500):
    z = np.array(Z0_64, float); res = [z.copy()]; k = int(round(1 / paso))
    for _ in range(T):
        for _ in range(k):
            z = z + paso * seird(z, beta)
        res.append(z.copy())
    return np.array(res)


def laboratorio64():
    out = {}
    for nombre, b2 in (("Constante", 0.30), ("Cambio de beta", 0.12)):
        Z = escenario64(beta2=b2)
        out[nombre] = dict(Z=Z, dia=int(Z[:, 2].argmax()), max=float(Z[:, 2].max()),
                           conservacion=float(np.abs(Z.sum(1) - N64).max()), final=Z[-1])
    return out


# ------------------------------------------------------------------ cap. 65: conteos y nowcast
def simular65(T=560, D=14, semilla=65, retraso_media=4.0, cambio_retraso=None):
    rng = np.random.default_rng(semilla)
    u = np.arange(T)
    m = 18 + 70 * np.exp(-((u - 150) / 40) ** 2) + 45 * np.exp(-((u - 410) / 50) ** 2)
    lam = rng.gamma(20, m / 20)
    Nu = rng.poisson(lam)
    def probs(media):
        d = np.arange(D + 1); w = (d + 1) ** 1.5 * np.exp(-d / (media / 2.2))
        return w / w.sum()
    tri = np.zeros((T, D + 1), dtype=int)
    for i in range(T):
        media = retraso_media if cambio_retraso is None or i < cambio_retraso[0] else cambio_retraso[1]
        tri[i] = rng.multinomial(Nu[i], probs(media))
    rep = np.zeros(T + D, dtype=int)
    for d in range(D + 1):
        rep[d:d + T] += tri[:, d]
    return dict(Nu=Nu, tri=tri, rep=rep[:T], m=m, D=D)


def disenar65(r):
    ids = np.arange(14, len(r))
    X = np.column_stack([np.log1p(r[ids - 1]), np.log1p(r[ids - 7]),
                         np.log1p(np.array([r[i - 14:i].mean() for i in ids])),
                         np.sin(2 * np.pi * ids / 7), np.cos(2 * np.pi * ids / 7)])
    return ids, X


def laboratorio65(semilla=65, alphas=(0.01, 0.1, 1.0), **kw):
    s = simular65(semilla=semilla, **kw)
    r = s["rep"]; ids, X = disenar65(r)
    tr, va, te = ids < 330, (ids >= 330) & (ids < 430), ids >= 430
    val = {}
    for a in alphas:
        p = PoissonRegressor(alpha=a, max_iter=1000).fit(X[tr], r[ids[tr]]).predict(X[va])
        val[a] = mae(p, r[ids[va]])
    a = min(val, key=val.get)
    mod = PoissonRegressor(alpha=a, max_iter=1000).fit(X[tr], r[ids[tr]])
    p = mod.predict(X[te])
    return dict(sim=s, ids=ids, te=te, pred=p, alpha=a, val=val, modelo=mod, X=X,
                mae=mae(p, r[ids[te]]), ingenuo=mae(r[ids[te] - 7], r[ids[te]]))


def nowcast65(s, corte=500, antiguedad=7):
    tri, D = s["tri"], s["D"]
    maduras = np.arange(0, corte - D + 1)                  # todos sus retrasos ya se observaron
    F = np.cumsum(tri[maduras].sum(0)) / tri[maduras].sum()
    filas = []
    for a in range(antiguedad):
        u = corte - a
        parcial = tri[u, :a + 1].sum()
        filas.append((a, u, F[a], parcial, parcial / F[a], s["Nu"][u]))
    return pd.DataFrame(filas, columns=["antiguedad", "cohorte", "F", "parcial", "nowcast", "final"])


# ------------------------------------------------------------------ cap. 66: contaminación
W66 = np.array([[0, .5, .5, 0], [.5, 0, 0, .5], [.5, 0, 0, .5], [0, .5, .5, 0]])   # 2x2 por borde


def simular66(T=1680, semilla=66):
    rng = np.random.default_rng(semilla)
    lw = np.zeros(T)
    for t in range(1, T):
        lw[t] = 0.9 * lw[t - 1] + rng.normal(0, 0.25)
    viento = np.exp(lw)                                      # positivo y con memoria
    alfa = np.array([3.2, 3.6, 4.0, 4.4])
    y = np.zeros((T, 4)); y[0] = 9
    for t in range(1, T):
        y[t] = (alfa + 0.38 * y[t - 1] + 0.21 * W66 @ y[t - 1] - 1.4 * viento[t - 1]
                + 2.0 * np.sin(2 * np.pi * (t - 8) / 24) + rng.normal(0, 1.5, 4))
        y[t] = np.maximum(y[t], 0.1)
    return y, viento


def disenar66(y, viento, W=W66, espacial=True, vecino=None):
    ids = np.arange(24, len(y)); M = y.shape[1]
    br = lambda v: np.broadcast_to(np.asarray(v)[:, None], (len(ids), M))
    cols = [y[ids - 1], y[ids - 24], br(np.sin(2 * np.pi * ids / 24)), br(np.cos(2 * np.pi * ids / 24)),
            br(viento[ids - 1])]
    if espacial:
        cols.append(y[ids - 1] @ W.T if vecino is None else vecino[ids - 1])
    cols += [np.broadcast_to((np.arange(M) == m).astype(float), (len(ids), M)) for m in range(M)]
    return ids, np.stack(cols, axis=-1)


def ajustar66(y, viento, **kw):
    ids, X = disenar66(y, viento, **kw)
    tr, va, te = ids < 1000, (ids >= 1000) & (ids < 1300), ids >= 1300
    F = X.shape[-1]
    m = Ridge(alpha=1.0).fit(X[tr].reshape(-1, F), y[ids[tr]].ravel())
    P = np.maximum(0, m.predict(X.reshape(-1, F)).reshape(-1, y.shape[1]))
    E = np.abs(P - y[ids])
    return dict(ids=ids, P=P, va=va, te=te, val=E[va].mean(), prueba=E[te].mean(),
                estacion=E[te].mean(0), modelo=m)


def laboratorio66(semilla=66):
    y, viento = simular66(semilla=semilla)
    loc = ajustar66(y, viento, espacial=False)
    esp = ajustar66(y, viento, espacial=True)
    ids = loc["ids"]
    return dict(y=y, viento=viento, local=loc, espacial=esp,
                persistencia=mae(y[ids[loc["te"]] - 1], y[ids[loc["te"]]]))


# ------------------------------------------------------------------ cap. 67: volatilidad
FIX67 = pd.DataFrame({"fecha": ["14/12/2026", "15/12/2026", "16/12/2026", "17/12/2026", "18/12/2026"],
                      "fix": [19.8735, 19.8737, 19.9660, 19.9257, 20.0927]})


def simular67(T=1800, w=0.04, a=0.12, b=0.83, semilla=67, cambio=None):
    rng = np.random.default_rng(semilla)
    z = rng.standard_normal(T)
    h = np.zeros(T); r = np.zeros(T); h[0] = w / (1 - a - b)
    for t in range(T):
        if t:
            ww = w if cambio is None or t < cambio[0] else w * cambio[1]
            h[t] = ww + a * r[t - 1] ** 2 + b * h[t - 1]
        r[t] = np.sqrt(h[t]) * z[t]
    return r, h


def ewma67(r, lam, ent=1000):
    f = np.zeros(len(r)); f[:ent] = np.mean(r[:ent] ** 2)
    for t in range(ent, len(r)):
        f[t] = max(lam * f[t - 1] + (1 - lam) * r[t - 1] ** 2, 1e-8)
    return f


def qlike(f, r2):
    return float(np.mean(np.log(f) + r2 / f))


def laboratorio67(semilla=67, lams=(0.85, 0.90, 0.94, 0.97), cortes=(1000, 1400, 1800), **kw):
    r, h = simular67(semilla=semilla, **kw)
    e, v, p = cortes
    const = np.full(len(r), np.mean(r[:e] ** 2))
    val = {l: qlike(ewma67(r, l, e)[e:v], r[e:v] ** 2) for l in lams}
    lam = min(val, key=val.get)
    f = ewma67(r, lam, e)
    te = slice(v, p)
    return dict(r=r, h=h, lam=lam, val=val, f=f, const=const,
                tabla={"Constante": (qlike(const[te], r[te] ** 2), np.sqrt(np.mean((const[te] - h[te]) ** 2))),
                       "EWMA": (qlike(f[te], r[te] ** 2), np.sqrt(np.mean((f[te] - h[te]) ** 2)))})


if __name__ == "__main__":
    a = laboratorio63()
    print("Unidad   MAE Ridge   MAE ingenuo 7")
    for u, m1, m2 in zip(UNIDADES63, a["mae_unidad"], a["mae_ing"]):
        print(f"{u:6s} {m1:10.2f} {m2:14.2f}")
    print(f"Media  {a['mae_unidad'].mean():10.2f} {a['mae_ing'].mean():14.2f}")
    print(f"alpha {a['alpha']:g}   MAE de la suma diaria {a['mae_suma']:.2f} frente a {a['mae_suma_ing']:.2f}")
    b = laboratorio64()
    print("Escenario        Día de máximo I   Máximo I   Conservación")
    for k, v in b.items():
        print(f"{k:16s} {v['dia']:10d} {v['max']:14.2f} {v['conservacion']:12.1e}")
    c = laboratorio65()
    print(f"alpha {c['alpha']:g}  MAE val {c['val'][c['alpha']]:.3f}  MAE prueba {c['mae']:.3f}  ingenuo 7 {c['ingenuo']:.3f}")
    nc = nowcast65(c["sim"])
    print(nc.round(4).to_string(index=False))
    print(f"MAE parcial {mae(nc.parcial, nc.final):.3f}  MAE nowcast {mae(nc.nowcast, nc.final):.3f}")
    d = laboratorio66()
    print("Modelo     MAE validación   MAE prueba")
    for k in ("local", "espacial"):
        print(f"{k.capitalize():10s} {d[k]['val']:12.4f} {d[k]['prueba']:12.4f}")
    print(f"Persistencia {d['persistencia']:23.4f}")
    print("por estación local   ", np.round(d["local"]["estacion"], 4))
    print("por estación espacial", np.round(d["espacial"]["estacion"], 4))
    e = laboratorio67()
    print("QLIKE validación", {k: round(v, 4) for k, v in e["val"].items()}, "lambda", e["lam"])
    print("Modelo      QLIKE    RMSE varianza simulada")
    for k, (q, rm) in e["tabla"].items():
        print(f"{k:10s} {q:7.4f} {rm:12.4f}")
    fx = FIX67.fix.to_numpy()
    print("100 r_t FIX:", np.round(100 * np.diff(np.log(fx)), 4))

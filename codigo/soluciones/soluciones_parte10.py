"""Solucionario de los capítulos 63–67: ejercicios de programación de la Parte X (datos sintéticos)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor, Ridge
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parte10"))
import proyectos as P                                              # noqa: E402

r2 = lambda v: round(float(v), 2)
r4 = lambda v: round(float(v), 4)


def cap63():
    r = {}
    a = P.laboratorio63(cada=30, factor=0.70, fase=29)
    r["63.4 cierre parcial cada 30 d"] = ([r2(v) for v in a["mae_unidad"]], r2(a["mae_unidad"].mean()),
                                          r2(a["mae_ing"].mean()), a["alpha"])
    b = P.laboratorio63(calendario=False)
    r["63.5 sin calendario"] = ([r2(v) for v in b["mae_unidad"]], r2(b["mae_unidad"].mean()), r2(b["mae_suma"]), b["alpha"])
    # 63.6: tabla con el formato largo de un CSV abierto (sintético) y rezagos por unidad
    fechas, y, _, _ = P.simular63()
    filas = []
    for j, (linea, est) in enumerate((("1", "Pino Suárez"), ("2", "Pino Suárez"), ("3", "Hidalgo"))):
        for i, f in enumerate(fechas[:60]):
            if (j, i) == (2, 20):
                continue                                          # día sin registro
            filas.append((f.strftime("%Y-%m-%d"), linea, est, int(y[i, j])))
    filas.append(filas[5])                                        # fila duplicada
    panel = pd.DataFrame(filas, columns=["fecha", "linea", "estacion", "afluencia"])
    dup = int(panel.duplicated(["fecha", "linea", "estacion"]).sum())
    panel = panel.drop_duplicates(["fecha", "linea", "estacion"])
    panel["fecha"] = pd.to_datetime(panel.fecha)
    completo = (panel.set_index("fecha").groupby(["linea", "estacion"]).afluencia
                .apply(lambda s: s.asfreq("D")).reset_index())
    faltan = int(completo.afluencia.isna().sum())
    completo["lag7"] = completo.groupby(["linea", "estacion"]).afluencia.shift(7)
    sin_lag = completo.groupby(["linea", "estacion"]).lag7.apply(lambda s: int(s.isna().sum())).to_dict()
    r["63.6"] = dict(unidades_por_nombre=int(panel.estacion.nunique()), unidades_linea_estacion=int(panel.groupby(["linea", "estacion"]).ngroups),
                     duplicados=dup, dias_faltantes=faltan, lag7_vacios=sin_lag)
    # 63.7: evaluación por periodos con reajuste en cada origen
    fechas, y, evento, dow = P.simular63()
    ids, X, Z, esc = P.disenar63(y, evento, dow)
    F = X.shape[-1]; per = []
    for ini in range(450, 560, 28):
        fin = min(ini + 28, 560)
        tr = ids < ini; te = (ids >= ini) & (ids < fin)
        m = Ridge(alpha=0.1).fit(X[tr].reshape(-1, F), Z[tr].ravel())
        p = np.maximum(0, m.predict(X[te].reshape(-1, F)).reshape(-1, 3) * esc)
        o = y[ids[te]]
        per.append((ini, fin - 1, r2(np.abs(p - o).mean()), r2(np.abs(y[ids[te] - 7] - o).mean())))
    r["63.7"] = per
    return r


def cap64():
    r = {}
    ref = P.escenario64()
    for paso in (1.0, 0.5, 0.1):
        E = P.euler64(0.30, paso)
        r[f"64.5 Euler {paso}"] = (int(E[:, 2].argmax()), r2(E[:, 2].max()), r2(np.abs(E[:, 2] - ref[:, 2]).max()),
                                   f"{np.abs(E.sum(1) - P.N64).max():.1e}", bool((E >= 0).all()))
    out = {}
    for c in (30, 45, 60):
        Z = P.escenario64(beta2=0.12, cambio=c)
        out[c] = (int(Z[:, 2].argmax()), r2(Z[:, 2].max()), r2(Z[-1, 4]))
    r["64.6"] = out
    # 64.7: observación con detección 0.3, retraso discreto y binomial negativa
    Z = P.escenario64()
    inc = P.SIG64 * Z[:, 1]                                       # nuevos infecciosos esperados por día
    d = np.arange(11); pd_ = stats.gamma(3, scale=1).pdf(d + .5); pd_ /= pd_.sum()
    lam = 0.3 * np.convolve(inc, pd_)[:len(inc)]
    rng = np.random.default_rng(647); k = 10
    C = rng.negative_binomial(k, k / (k + lam))
    r["64.7"] = dict(pico_inc=int(inc.argmax()), pico_obs=int(C.argmax()), retraso_medio=r2((d * pd_).sum()),
                     total_inc=r2(inc.sum()), total_obs=int(C.sum()), razon=r4(C.sum() / inc.sum()))
    sens = {}
    for b in (0.25, 0.30, 0.35):
        for s in (0.15, 0.20, 0.25):
            Zs = P.escenario64(beta1=b, beta2=b, sig=s)
            sens[(b, s)] = (int(Zs[:, 2].argmax()), int(Zs[:, 2].max()), int(Zs[-1, 4]))
    r["64.8"] = sens
    # 64.9: dos regiones con mezcla de contactos
    Nr = np.array([60_000, 40_000]); Cm = np.array([[0.9, 0.1], [0.1, 0.9]])
    from scipy.integrate import solve_ivp
    def f(t, z):
        S, E, I, R, D = z.reshape(5, 2)
        lam = 0.30 * Cm @ (I / Nr)
        a = lam * S
        return np.concatenate([-a, a - 0.2 * E, 0.2 * E - 0.11 * I, 0.1 * I, 0.01 * I])
    z0 = np.array([59_985, 40_000, 10, 0, 5, 0, 0, 0, 0, 0], float)
    o = solve_ivp(f, (0, 500), z0, t_eval=np.arange(501), rtol=1e-9, atol=1e-8, max_step=1)
    Y = o.y.reshape(5, 2, -1)
    r["64.9"] = dict(picos=[int(Y[2, i].argmax()) for i in (0, 1)], maximos=[r2(Y[2, i].max()) for i in (0, 1)],
                     conservacion=[f"{np.abs(Y[:, i].sum(0) - Nr[i]).max():.1e}" for i in (0, 1)])
    return r


def cap65():
    r = {}
    base = P.laboratorio65()
    s2 = P.simular65(cambio_retraso=(480, 7.0))
    nc_viejo = P.nowcast65(s2)
    r["65.4"] = dict(parcial=r2(P.mae(nc_viejo.parcial, nc_viejo.final)), nowcast=r2(P.mae(nc_viejo.nowcast, nc_viejo.final)),
                     sesgo=r2((nc_viejo.nowcast - nc_viejo.final).mean()),
                     sin_cambio=r2(P.mae(P.nowcast65(base["sim"]).nowcast, P.nowcast65(base["sim"]).final)))
    # 65.5: intervalos del 90 % Poisson frente a binomial negativa con kappa por momentos
    rr = base["sim"]["rep"]; ids, X = base["ids"], base["X"]
    tr = ids < 330; te = base["te"]
    mu_tr = base["modelo"].predict(X[tr]); y_tr = rr[ids[tr]]
    kappa = float(np.sum(mu_tr ** 2) / max(np.sum((y_tr - mu_tr) ** 2 - mu_tr), 1e-9))
    mu, yt = base["pred"], rr[ids[te]]
    lo_p, hi_p = stats.poisson.ppf(.05, mu), stats.poisson.ppf(.95, mu)
    pnb = kappa / (kappa + mu)
    lo_n, hi_n = stats.nbinom.ppf(.05, kappa, pnb), stats.nbinom.ppf(.95, kappa, pnb)
    r["65.5"] = dict(kappa=r2(kappa), cob_poisson=r4(((yt >= lo_p) & (yt <= hi_p)).mean()), anch_poisson=r2((hi_p - lo_p).mean()),
                     cob_nb=r4(((yt >= lo_n) & (yt <= hi_n)).mean()), anch_nb=r2((hi_n - lo_n).mean()))
    res = []
    for c in range(460, 551, 10):
        nc = P.nowcast65(base["sim"], corte=c)
        res.append((P.mae(nc.parcial, nc.final), P.mae(nc.nowcast, nc.final)))
    res = np.array(res)
    r["65.6"] = dict(cortes=10, parcial=r2(res[:, 0].mean()), nowcast=r2(res[:, 1].mean()),
                     peor_nowcast=r2(res[:, 1].max()))
    return r


def cap66():
    r = {}
    y, v = P.simular66()
    rng = np.random.default_rng(665)
    falta = rng.random(len(y)) < 0.2                              # la estación B pierde 20 % de horas
    obs = y.copy(); obs[falta, 1] = np.nan
    def vecino(estrategia):
        V = np.zeros_like(y)
        B = obs[:, 1].copy()
        if estrategia == "cero":
            B = np.nan_to_num(B, nan=0.0)
        elif estrategia == "ultimo":
            B = pd.Series(B).ffill().to_numpy()
        Yb = obs.copy(); Yb[:, 1] = B
        for s in range(4):
            vec = np.flatnonzero(P.W66[s])
            vals = Yb[:, vec]
            V[:, s] = np.nanmean(vals, 1) if estrategia == "disponibles" else vals.mean(1)
        return V
    out = {}
    for est in ("cero", "ultimo", "disponibles"):
        a = P.ajustar66(y, v, vecino=vecino(est))
        out[est] = r4(a["estacion"][[0, 3]].mean())
    out["completo"] = r4(P.ajustar66(y, v)["estacion"][[0, 3]].mean())
    r["66.4 MAE prueba en A y D"] = out
    d = np.array([[0, 1, 1, np.sqrt(2)], [1, 0, np.sqrt(2), 1], [1, np.sqrt(2), 0, 1], [np.sqrt(2), 1, 1, 0]])
    Wd = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0); Wd /= Wd.sum(1, keepdims=True)
    r["66.5"] = {nom: (r4(P.ajustar66(y, v, W=W)["val"]), r4(P.ajustar66(y, v, W=W)["prueba"])) for nom, W in (("contigüidad", P.W66), ("distancia", Wd))}
    esp = P.ajustar66(y, v)
    ids, te = esp["ids"], esp["te"]
    E = np.abs(esp["P"][te] - y[ids[te]])
    hora = ids[te] % 24
    porh = np.array([E[hora == h].mean() for h in range(24)])
    r["66.6"] = dict(estacion=[r4(x) for x in E.mean(0)], hora_peor=int(porh.argmax()), mae_peor=r4(porh.max()),
                     hora_mejor=int(porh.argmin()), mae_mejor=r4(porh.min()))
    va = esp["va"]
    Ev = np.abs(esp["P"][va] - y[ids[va]])
    k = int(np.ceil((len(Ev) + 1) * 0.9))
    qs = np.sort(Ev, 0)[k - 1]
    qg = np.sort(Ev.ravel())[int(np.ceil((Ev.size + 1) * 0.9)) - 1]
    r["66.7"] = dict(radio_estacion=[r4(x) for x in qs], cob_estacion=[r4(x) for x in (E <= qs).mean(0)],
                     radio_comun=r4(qg), cob_comun=[r4(x) for x in (E <= qg).mean(0)])
    return r


def cap67():
    r = {}
    fx = P.FIX67.fix.to_numpy()
    r["67.5"] = [r4(x) for x in 100 * np.diff(np.log(fx))]
    filas = []
    for s in range(67, 72):
        a = P.laboratorio67(semilla=s)
        filas.append((s, a["lam"], r4(a["tabla"]["Constante"][0]), r4(a["tabla"]["EWMA"][0])))
    r["67.6"] = filas
    a = P.laboratorio67(cambio=(1500, 3.0))
    r["67.7"] = dict(lam=a["lam"], **{k: (r4(v[0]), r4(v[1])) for k, v in a["tabla"].items()})
    cortes = []
    for c in ((600, 1000, 1400), (800, 1200, 1600), (1000, 1400, 1800)):
        a = P.laboratorio67(cortes=c)
        cortes.append((c, a["lam"], r4(a["tabla"]["Constante"][0]), r4(a["tabla"]["EWMA"][0])))
    r["67.8"] = cortes
    rr, h = P.simular67()
    a = P.laboratorio67()
    w, al, be = 0.04, 0.12, 0.83; hbar = w / (1 - al - be)
    res = {}
    for H in (1, 5, 10, 20):
        orig = np.arange(1400, 1800 - H + 1)
        obj = orig + H - 1
        f_e = a["f"][orig]                                        # EWMA: pronóstico plano
        h1 = w + al * rr[orig - 1] ** 2 + be * h[orig - 1]        # GARCH con parámetros verdaderos (oráculo)
        f_g = hbar + (al + be) ** (H - 1) * (h1 - hbar)
        c = a["const"][obj]
        res[H] = {k: r4(P.qlike(f, rr[obj] ** 2)) for k, f in (("Constante", c), ("EWMA", f_e), ("GARCH verdadero", f_g))}
    r["67.9"] = res
    return r


if __name__ == "__main__":
    for f in (cap63, cap64, cap65, cap66, cap67):
        for k, v in f().items():
            print(k, v)

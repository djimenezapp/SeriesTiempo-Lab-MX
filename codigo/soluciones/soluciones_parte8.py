"""Solucionario de los capítulos 51–54: ejercicios de programación (NumPy, sin autograd)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parte8"))
import redes_numpy as R                                           # noqa: E402
import modelos_avanzados as MA                                    # noqa: E402

r5 = lambda v: round(float(v), 5)
EP = 65


def ridge_mae(d, alpha=1.0):
    Xtr, Ytr = d["X"][d["tr"] | d["va"]], d["Y"][d["tr"] | d["va"]]
    A = np.column_stack([np.ones(len(Ytr)), Xtr])
    P = alpha * np.eye(A.shape[1]); P[0, 0] = 0
    b = np.linalg.solve(A.T @ A + P, A.T @ Ytr)
    Xte = np.column_stack([np.ones(d["te"].sum()), d["X"][d["te"]]])
    pred = (Xte @ b) * d["sd"] + d["mu"]
    return float(np.mean(np.abs(d["y"][d["idx"][d["te"]]] - pred)))


def cap51():
    r = {}
    d = R.preparar(R.serie(), 24)
    res = {}
    for H in (8, 32):
        p, info = R.entrenar("mlp", d, H=H, epocas=EP)
        res[H] = (R.n_parametros(p), r5(info["mse_val"]), r5(R.evaluar("mlp", p, d, "va")[0]))
    r["51.11"] = res
    H = min(res, key=lambda k: res[k][1])
    p, _ = R.entrenar("mlp", d, H=H, epocas=EP)
    r["51.12"] = (H, r5(R.evaluar("mlp", p, d)[0]), r5(ridge_mae(d)))
    r["51.13"] = {s: r5(R.evaluar("mlp", R.entrenar("mlp", d, H=H, epocas=EP, semilla=s)[0], d)[0])
                  for s in (54, 55, 56)}
    return r


def cap52():
    r = {}
    res, mods = {}, {}
    for L in (12, 48):
        d = R.preparar(R.serie(), L)
        p, info = R.entrenar("rnn", d, H=6, epocas=EP)
        res[L] = (r5(info["mse_val"]), r5(R.evaluar("rnn", p, d, "va")[0])); mods[L] = (p, d)
    r["52.11"] = res
    L = min(res, key=lambda k: res[k][0]); p, d = mods[L]
    r["52.12"] = (L, r5(R.evaluar("rnn", p, d)[0]), r5(R.ingenuo24(d)))
    r["52.13"] = {a: [float(f"{a ** k:.6g}") for k in (1, 12, 24, 48)] for a in (0.5, 0.9, 1.1)}
    return r


def cap53():
    r = {}
    y = R.serie_ar36()
    res, mods = {}, {}
    for L in (12, 48):
        d = R.preparar(y, L)
        p, info = R.entrenar("lstm", d, H=6, epocas=EP)
        res[L] = (r5(info["mse_val"]), r5(R.evaluar("lstm", p, d, "va")[0])); mods[L] = (p, d)
    r["53.11"] = res
    L = min(res, key=lambda k: res[k][0]); p, d = mods[L]
    t = d["idx"][d["te"]]
    oraculo = float(np.mean(np.abs(y[t] - 0.85 * y[t - 36])))
    r["53.12"] = (L, r5(R.evaluar("lstm", p, d)[0]), r5(ridge_mae(d)), r5(oraculo))
    r["53.13"] = {f: [float(f"{f ** k:.4g}") for k in (1, 12, 36, 48)] for f in (0.2, 0.8, 0.95, 0.99)}
    return r


def cap54():
    r = {}
    d = R.preparar(R.serie(), 24)
    res = {}
    for tipo, H in (("gru", 8), ("lstm", 7)):
        maes = []
        for s in (54, 55, 56):
            p, _ = R.entrenar(tipo, d, H=H, epocas=EP, semilla=s)
            maes.append(R.evaluar(tipo, p, d)[0])
        res[tipo] = (R.n_parametros(p), [r5(m) for m in maes])
    r["54.11"] = res
    p, _ = R.entrenar("gru", d, H=8, epocas=EP, semilla=54)
    rec = R.recursivo("gru", p, d, 599, 24)
    obs = d["y"][600:624]
    upd = R.evaluar("gru", p, d)[1][:24]
    r["54.12"] = (r5(np.mean(np.abs(obs - rec))), r5(np.mean(np.abs(obs - upd))))
    r["54.13"] = {k: (r5(np.mean(v[1])), r5(np.std(v[1], ddof=1)), (min(v[1]), max(v[1]))) for k, v in res.items()}
    return r


def cap55():
    r = {}
    d = R.preparar(R.serie(), 24)
    val = {}
    for dil in ((1, 2), (1, 4), (1, 8)):
        p, info = MA.cnn_entrenar(d, dil)
        val[dil] = (MA.campo_receptivo(3, dil), r5(info["mae_val"]), r5(MA.mae_orig(d, MA.cnn_adelante(p, d["X"][d["te"]], dil)[0], d["te"])))
    dil = min(val, key=lambda k: val[k][1])
    r["55.10"] = ({str(k): v[:2] for k, v in val.items()}, str(dil), val[dil][2])
    p, _ = MA.cnn_entrenar(d)
    z = (d["y"] - d["mu"]) / d["sd"]
    t0 = 650; z2 = z.copy(); z2[t0:] += 100.0
    X1, _, i1 = R.ventanas(z, 24); X2, _, _ = R.ventanas(z2, 24)
    m = i1 <= t0                                     # ventanas que terminan antes de t0
    r["55.11"] = (int(m.sum()), float(np.max(np.abs(MA.cnn_adelante(p, X1[m])[0] - MA.cnn_adelante(p, X2[m])[0]))),
                  r5(np.max(np.abs(MA.cnn_adelante(p, X1[~m])[0] - MA.cnn_adelante(p, X2[~m])[0]))))
    a = MA.cnn_laboratorio(residual=True)
    r["55.12"] = (a["n_par"], r5(a["mae_val"]), r5(a["mae"]))
    r["55.13"] = {s_: (lambda x: (r5(x["mae"]), round(x["segundos"], 3)))(MA.cnn_laboratorio(s_)) for s_ in (54, 55, 56)}
    return r


def cap56():
    r = {}
    a = MA.att_laboratorio()
    d, p = a["d"], a["p"]
    T = MA.tokens(d)
    i = np.flatnonzero(d["te"])[0]
    base = MA.att_adelante(p, T[i:i + 1])[0][0, 0]
    T2 = T[i:i + 1].copy(); T2[0, -1, 0] += 1.0
    r["56.10"] = (bool(np.allclose(a["A"].sum(1), 1)), r5((MA.att_adelante(p, T2)[0][0, 0] - base) * d["sd"]))
    val = {}
    for cod in ("fase", "rezago", "ninguna"):
        q, info = MA.att_entrenar(d, codif=cod)
        val[cod] = (r5(info["mae_val"]), r5(MA.mae_orig(d, MA.att_adelante(q, MA.tokens(d, cod)[d["te"]])[0][:, 0], d["te"])))
    g = min(val, key=lambda k: val[k][0])
    r["56.11"] = ({k: v[0] for k, v in val.items()}, g, val[g][1])
    pesos, maes = [], []
    for s_ in (54, 55, 56):
        x = MA.att_laboratorio(s_); pesos.append(x["A"].mean(0)); maes.append(r5(x["mae"]))
    cor = np.corrcoef(pesos)
    r["56.12"] = (maes, [r5(cor[0, 1]), r5(cor[0, 2]), r5(cor[1, 2])])
    H = 6
    q, info = MA.att_entrenar(d, H=H)
    Yh = MA.objetivos_h(d, H); te = d["te"] & (d["idx"] + H - 1 < 720)
    err = np.abs((MA.att_adelante(q, T[te])[0] - Yh[te]) * d["sd"]).mean(0)
    r["56.13"] = (r5(info["mae_val"]), [r5(v) for v in err])
    return r


def cap57():
    r = {}
    out = {}
    for pre in (24, 48, 72):
        res, _ = MA.transferencia(prefijo=pre)
        out[pre] = {k: r5(v.mean()) for k, v in res.items()}
    r["57.10"] = out
    res, _ = MA.transferencia(cambio=True)
    r["57.11"] = {k: r5(v.mean()) for k, v in res.items()}
    return r


if __name__ == "__main__":
    for f in (cap51, cap52, cap53, cap54, cap55, cap56, cap57):
        for k, v in f().items():
            print(k, v)

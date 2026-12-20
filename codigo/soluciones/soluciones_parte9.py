"""Solucionario de los capítulos 58–62: ejercicios de programación de la Parte IX."""
import json
import sys
import time
import tempfile
import os
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parte9"))
import temas_avanzados as TA                                       # noqa: E402

r4 = lambda v: round(float(v), 4)


def cap58():
    r = {}
    base = TA.laboratorio58()
    ref = base["ref"]
    acf_ref = np.array([TA.acf(ref, k) for k in range(1, 25)])
    for L in (6, 12, 24):
        a = TA.laboratorio58(L=L)
        dist = np.median([np.abs(np.array([TA.acf(s, k) for k in range(1, 25)]) - acf_ref).mean() for s in a["sint"]])
        r[f"58.5 L={L}"] = [r4(v) for v in a["bloques"]] + [r4(dist)]
    dist_iid = np.median([np.abs(np.array([TA.acf(s, k) for k in range(1, 25)]) - acf_ref).mean() for s in base["iid_s"]])
    r["58.5 IID dist"] = r4(dist_iid)
    # 58.6: dos sensores con innovaciones correlacionadas
    rng = np.random.default_rng(586)
    n = 720
    E = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], n) * .7
    U = np.zeros((n, 2))
    for t in range(1, n):
        U[t] = .74 * U[t - 1] + E[t]
    e = U[:480] - U[:480].mean(0)
    def conjunto(ind=False):
        out = []
        for _ in range(200):
            if ind:
                s = np.column_stack([TA.bootstrap_estacionario(e[:, j], 240, 12, rng) for j in (0, 1)])
            else:
                idx = TA.bootstrap_estacionario(np.arange(480), 240, 12, rng).astype(int)
                s = e[idx]
            out.append(np.corrcoef(s.T)[0, 1])
        return np.median(out)
    r["58.6"] = (r4(np.corrcoef(U[480:].T)[0, 1]), r4(conjunto()), r4(conjunto(True)))
    # 58.7: utilidad predictiva (entrenar con sintéticos, probar en la referencia retenida)
    def ajusta(x):
        return np.polyfit(x[:-1], x[1:], 1)
    def mae(c):
        return np.abs(ref[1:] - np.polyval(c, ref[:-1])).mean()
    r["58.7"] = dict(real=r4(mae(ajusta(base["e"]))),
                     IID=r4(np.median([mae(ajusta(s)) for s in base["iid_s"]])),
                     bloques=r4(np.median([mae(ajusta(s)) for s in base["sint"]])),
                     cero=r4(np.abs(ref[1:]).mean()), media_ref=r4(ref.mean()))
    # 58.8: conteos no negativos
    rng = np.random.default_rng(588)
    t = np.arange(720); a_ = np.zeros(720)
    for i in range(1, 720):
        a_[i] = .7 * a_[i - 1] + rng.normal(0, .2)
    lam = np.exp(np.log(5) + .4 * np.sin(2 * np.pi * t / 24) + a_)
    y = rng.poisson(lam)
    g = np.round(1 + 1.5 * rng.normal(size=720))
    r["58.8"] = dict(minimo=int(y.min()), media=r4(y.mean()), var=r4(y.var()), negativos_normal=r4((g < 0).mean()))
    return r


def cap59():
    r = {}
    for dv in (1.0,):
        b = TA.laboratorio59(deriva=dv)
        r["59.5"] = {k: (r4(v["cobertura"]), r4(v["baja"]), r4(v["alta"])) for k, v in b["res"].items()}
    # 59.6: recalibración causal con ventana de 240 puntuaciones
    for dv in (0.0, 1.0):
        b = TA.laboratorio59(deriva=dv)
        y, p, S = b["y"], b["p"], b["esc"]
        sc = np.abs(y - p) / S
        cub = []
        for t in range(720, 960):
            q = TA.cuantil_conforme(sc[t - 240:t], .1)       # sólo puntuaciones ya observadas
            cub.append(abs(y[t] - p[t]) <= q * S[t])
        r[f"59.6 deriva={dv}"] = (r4(b["res"]["Escalado"]["cobertura"]), r4(np.mean(cub)))
    out = {}
    for nivel in (.8, .9, .95):
        b = TA.laboratorio59(alpha=1 - nivel)
        out[nivel] = {k: (r4(v["cobertura"]), r4(v["anchura"])) for k, v in b["res"].items()}
    r["59.7"] = out
    b = TA.laboratorio59()
    y, p, S = b["y"], b["p"], b["esc"]
    res = {}
    for nombre, esc in (("Constante", np.ones(len(y))), ("Escalado", S)):
        z = (y[480:720] - p[480:720]) / esc[480:720]
        res[nombre] = [r4(TA.pinball(y[720:], p[720:] + np.quantile(z, tau) * esc[720:], tau).mean())
                       for tau in (.05, .5, .95)]
    r["59.8"] = res
    return r


def cap60():
    r = {}
    a = TA.laboratorio60(theta=0.0)
    r["60.5"] = {k: (r4(v["prueba"]), [r4(x) for x in v["b"]]) for k, v in a["modelos"].items() if k != "persistencia"}
    Wr, _ = TA.pesos_rejilla(); Wq, _ = TA.pesos_rejilla(reina=True)
    r["60.6"] = {nom: (r4(TA.laboratorio60(W_ajuste=W)["modelos"]["STAR"]["val"]),
                       r4(TA.laboratorio60(W_ajuste=W)["modelos"]["STAR"]["prueba"])) for nom, W in (("torre", Wr), ("reina", Wq))}
    base = TA.laboratorio60()
    Y, W = base["Y"], base["W"]
    out = {}
    bS = base["modelos"]["STAR"]["b"]; bA = base["modelos"]["AR local"]["b"]
    for h in (1, 2, 3, 4):
        e = {"STAR": [], "AR local": [], "persistencia": []}
        for o in range(200 - h, 300 - h):
            zS = Y[o].copy(); zA = Y[o].copy()
            for _ in range(h):
                zS = bS[0] + bS[1] * zS + bS[2] * (W @ zS)
                zA = bA[0] + bA[1] * zA
            e["STAR"].append(np.abs(Y[o + h] - zS).mean()); e["AR local"].append(np.abs(Y[o + h] - zA).mean())
            e["persistencia"].append(np.abs(Y[o + h] - Y[o]).mean())
        out[h] = {k: r4(np.mean(v)) for k, v in e.items()}
    r["60.7"] = out
    # 60.8: regiones nunca vistas (columna central) y fechas nuevas
    ocultas = np.array([i * 5 + 2 for i in range(5)])
    vistas = np.setdiff1d(np.arange(25), ocultas)
    WY = Y @ W.T
    Xv = np.column_stack([np.ones(139 * 20), WY[:139][:, vistas].ravel()])
    bv = np.linalg.lstsq(Xv, Y[1:140][:, vistas].ravel(), rcond=None)[0]
    pred = bv[0] + bv[1] * WY[199:299][:, ocultas]
    r["60.8"] = dict(b=[r4(x) for x in bv], mae_vecinos=r4(np.abs(Y[200:300][:, ocultas] - pred).mean()),
                     mae_cero=r4(np.abs(Y[200:300][:, ocultas]).mean()),
                     mae_star_conocidas=r4(np.abs((Y[1:] - base["modelos"]["STAR"]["P"])[199:][:, ocultas]).mean()))
    return r


def cap61():
    r = {}
    with tempfile.TemporaryDirectory() as tmp:
        ruta = os.path.join(tmp, "eventos.csv")
        TA.escribir61(ruta)
        ref = None; out = {}
        for tam in (5_000, 23_000, 100_000):
            t0 = time.perf_counter(); agg, nb = TA.agregar_por_bloques(ruta, tam); dt = time.perf_counter() - t0
            ref = agg if ref is None else ref
            out[tam] = (nb, bool((agg["sum"] == ref["sum"]).all() and (agg["count"] == ref["count"]).all()), round(dt, 2))
        r["61.5"] = out
        crudo = pd.read_csv(ruta)
        r["61.6"] = dict(filas=len(crudo), MB_tabla=round(crudo.memory_usage(deep=True).sum() / 1e6, 2),
                         MB_estados=round(ref[["sum", "count"]].memory_usage(deep=True).sum() / 1e6, 3))
        # 61.7: retrasos de llegada, duplicados y marca de agua de 1 h
        rng = np.random.default_rng(617)
        ev = crudo.copy()
        ev["llegada"] = ev.segundo + rng.exponential(600, len(ev)).astype(int)
        dup = ev.sample(frac=.01, random_state=617)
        ev = pd.concat([ev, dup]).sort_values("llegada", kind="stable")
        maximo_evento = ev.segundo.cummax()
        tardio = ev.segundo < (maximo_evento - 3600)
        unicos = ev.drop_duplicates("evento")
        ok = unicos.assign(hora=unicos.segundo // 3600).groupby(["sensor", "hora"]).valor.sum()
        r["61.7"] = dict(duplicados=int(len(dup)), tardios=int(tardio.sum()),
                         paridad_tras_deduplicar=bool((ok == ref["sum"]).all()))
        # 61.8: varianza combinable
        estados = {}
        for chunk in pd.read_csv(ruta, chunksize=23_000):
            chunk["hora"] = chunk.segundo // 3600
            for (s, h), g in chunk.groupby(["sensor", "hora"]).valor:
                x = g.to_numpy(float)
                nuevo = (len(x), x.mean(), ((x - x.mean()) ** 2).sum())
                estados[(s, h)] = TA.combinar_varianza(estados.get((s, h), (0, 0.0, 0.0)), nuevo)
        crudo["hora"] = crudo.segundo // 3600
        vref = crudo.groupby(["sensor", "hora"]).valor.var(ddof=1)
        dif = max(abs(estados[k][2] / (estados[k][0] - 1) - vref[k]) for k in vref.index)
        r["61.8"] = dict(grupos=len(estados), max_dif=f"{dif:.1e}")
    return r


def cap62():
    r = {}
    e = TA.laboratorio62(guardar=False)
    m = e["modelo"]
    def intenta(sol):
        try:
            TA.validar62(m, sol); return "acepta"
        except ValueError as err:
            return str(err)
    r["62.4"] = (intenta({"schema_version": 1, "history": [40] * 7, "horizon": 1}),
                 intenta({"schema_version": 1, "history": [40] * 7, "horizon": 2}))
    ok, corta, vacia, version = TA.prueba_servicio62(m, puerto=8766)
    r["62.5"] = (ok, vacia)
    # 62.6: fecha de origen y continuidad de la rejilla diaria
    def continuidad(fechas, origen):
        f = pd.to_datetime(fechas)
        return bool(len(f) == 7 and (np.diff(f.values).astype("timedelta64[D]").astype(int) == 1).all()
                    and f[-1] == pd.Timestamp(origen))
    dias = pd.date_range("2026-12-01", periods=7).strftime("%Y-%m-%d").tolist()
    hueco = dias[:3] + dias[4:] + ["2026-12-08"]                      # falta el 4 de diciembre
    r["62.6"] = (continuidad(dias, "2026-12-07"), continuidad(hueco, "2026-12-08"), continuidad(dias, "2026-12-08"))
    # 62.7: deriva de nivel en la prueba; alarma sin reentrenar
    y = TA.serie62(); y2 = y.copy(); y2[540:] += 3
    pred = np.array([TA.predecir62(m, y2[i - 7:i]) for i in range(480, 600)])
    err = np.abs(y2[480:] - pred)
    movil = np.convolve(err, np.ones(14) / 14, mode="valid")
    dias = np.arange(493, 600)
    for f in (1.25, 1.5):
        umbral = f * e["val"][m["alpha"]]
        al = dias[movil > umbral]
        r[f"62.7 x{f}"] = dict(umbral=r4(umbral), primera=int(al[0]) if len(al) else None,
                               falsas=int((al < 540).sum()), verdaderas=int((al >= 540).sum()))
    r["62.7 MAE"] = (r4(err[:60].mean()), r4(err[60:].mean()))
    # hash: cambiar un peso cambia la huella
    import hashlib
    h1 = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
    m2 = dict(m, weights=[m["weights"][0] + 1e-9] + m["weights"][1:])
    h2 = hashlib.sha256(json.dumps(m2, sort_keys=True).encode()).hexdigest()
    r["62.hash"] = (h1[:12], h2[:12])
    return r


if __name__ == "__main__":
    for f in (cap58, cap59, cap60, cap61, cap62):
        for k, v in f().items():
            print(k, v)

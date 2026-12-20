"""Laboratorios de la Parte IX (capítulos 58–62): datos sintéticos, intervalos calibrados,
STAR en una rejilla, agregación por bloques y un artefacto de pronóstico servido localmente."""
import hashlib
import json
import os
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]


def acf(x, k):
    """ACF muestral con media global y denominador común."""
    z = np.asarray(x, float) - np.mean(x)
    return float((z[k:] * z[:len(z) - k]).sum() / (z * z).sum())


# ------------------------------------------------------------------ cap. 58: datos sintéticos
def serie58(n=720, phi=0.74, sigma=0.7, semilla=58):
    rng = np.random.default_rng(semilla)
    t = np.arange(n)
    eps = rng.normal(0, sigma, n - 1)
    u = np.zeros(n)                                       # estado inicial cero
    for i in range(1, n):
        u[i] = phi * u[i - 1] + eps[i - 1]
    y = 8 + 0.005 * t + 2 * np.sin(2 * np.pi * t / 24) + u
    return y, rng


def determinista58(y, corte=480):
    n = len(y); t = np.arange(n)
    X = np.column_stack([np.ones(n), t, np.sin(2 * np.pi * t / 24), np.cos(2 * np.pi * t / 24)])
    b = np.linalg.lstsq(X[:corte], y[:corte], rcond=None)[0]
    return X @ b


def bootstrap_estacionario(e, n, L, rng):
    j = rng.integers(len(e)); out = np.empty(n)
    for i in range(n):
        if i and rng.random() < 1 / L:
            j = rng.integers(len(e))
        out[i] = e[j]
        j = (j + 1) % len(e)
    return out


def diagnostico58(x):
    return np.array([np.std(x), acf(x, 1), acf(x, 12)])


def laboratorio58(L=12, B=200, m=240, semilla=58):
    y, rng = serie58(semilla=semilla)
    det = determinista58(y)
    e = y[:480] - det[:480]; e = e - e.mean()
    ref = y[480:] - det[480:]
    iid_s = [rng.choice(e, m, replace=True) for _ in range(B)]
    iid = [diagnostico58(x) for x in iid_s]
    sint = [bootstrap_estacionario(e, m, L, rng) for _ in range(B)]
    blo = [diagnostico58(s) for s in sint]
    ejemplo = det[480:] + sint[0]
    return dict(y=y, det=det, e=e, ref=ref, iid=np.median(iid, 0), bloques=np.median(blo, 0), sint=sint, iid_s=iid_s,
                referencia=diagnostico58(ref), acf_ent=acf(e, 1), ejemplo=ejemplo)


# ------------------------------------------------------------------ cap. 59: intervalos
def serie59(n=960, semilla=59):
    rng = np.random.default_rng(semilla)
    t = np.arange(n); alto = (t % 24) >= 12
    y = 5 + 1.8 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, n) * np.where(alto, 1.1, 0.25)
    return t, y, alto


def cuantil_conforme(puntajes, alpha):
    k = int(np.ceil((len(puntajes) + 1) * (1 - alpha)))
    return np.inf if k > len(puntajes) else float(np.sort(puntajes)[k - 1])


def puntaje_intervalo(lo, hi, y, alpha):
    return (hi - lo) + 2 / alpha * np.maximum(lo - y, 0) + 2 / alpha * np.maximum(y - hi, 0)


def pinball(y, q, tau):
    return (tau - (y < q)) * (y - q)


def laboratorio59(alpha=0.1, semilla=59, deriva=0.0):
    t, y, alto = serie59(semilla=semilla)
    n = len(y)
    X = np.column_stack([np.ones(n), np.sin(2 * np.pi * t / 24), np.cos(2 * np.pi * t / 24)])
    b = np.linalg.lstsq(X[:480], y[:480], rcond=None)[0]
    p = X @ b
    if deriva:                                            # amplitud creciente sólo en la prueba
        y = y.copy(); tt = t >= 720
        y[tt] = p[tt] + (y[tt] - p[tt]) * (1 + deriva * (t[tt] - 720) / 240)
    r = np.abs(y - p)
    esc = np.where(alto, np.median(r[:480][alto[:480]]), np.median(r[:480][~alto[:480]]))
    ca, te = slice(480, 720), slice(720, 960)
    res = {}
    for nombre, S in (("Constante", np.ones(n)), ("Escalado", esc)):
        q = cuantil_conforme(r[ca] / S[ca], alpha)
        lo, hi = p - q * S, p + q * S
        cub = (y[te] >= lo[te]) & (y[te] <= hi[te])
        res[nombre] = dict(q=q, cobertura=cub.mean(), anchura=(hi - lo)[te].mean(),
                           IS=puntaje_intervalo(lo[te], hi[te], y[te], alpha).mean(),
                           baja=cub[~alto[te]].mean(), alta=cub[alto[te]].mean(), lo=lo, hi=hi)
    return dict(t=t, y=y, p=p, esc=esc, alto=alto, res=res,
                k=int(np.ceil((240 + 1) * (1 - alpha))))


# ------------------------------------------------------------------ cap. 60: STAR
def pesos_rejilla(lado=5, reina=False):
    c = np.array([(i, j) for i in range(lado) for j in range(lado)])
    d = np.abs(c[:, None] - c[None, :])
    B = ((d.sum(2) == 1) | (reina & (d.max(2) == 1))).astype(float)
    np.fill_diagonal(B, 0)
    return B / B.sum(1, keepdims=True), c


def moran(e, W):
    z = e - e.mean()
    return float(len(e) * (z @ W @ z) / (W.sum() * (z @ z)))


def simular60(T=300, phi=0.35, theta=0.5, sigma=0.5, semilla=60, W=None):
    if W is None:
        W, _ = pesos_rejilla()
    rng = np.random.default_rng(semilla)
    M = len(W); A = phi * np.eye(M) + theta * W
    Y = np.zeros((T, M))
    for t in range(1, T):
        Y[t] = A @ Y[t - 1] + rng.normal(0, sigma, M)
    return Y


def ajustar60(Y, W, columnas=(0, 1, 2), hasta=139):
    T, M = Y.shape
    X = np.stack([np.ones((T - 1, M)), Y[:-1], Y[:-1] @ W.T], axis=-1)[:, :, list(columnas)]
    tg = np.arange(1, T)
    tr = tg <= hasta
    b = np.linalg.lstsq(X[tr].reshape(-1, X.shape[-1]), Y[1:][tr].ravel(), rcond=None)[0]
    return b, X @ b


def laboratorio60(semilla=60, theta=0.5, W_ajuste=None):
    W, coords = pesos_rejilla()
    Y = simular60(semilla=semilla, theta=theta, W=W)
    Wa = W if W_ajuste is None else W_ajuste
    tg = np.arange(1, len(Y))
    va, te = (tg >= 140) & (tg <= 199), tg >= 200
    out = {}
    for nombre, cols in (("AR local", (0, 1)), ("STAR", (0, 1, 2))):
        b, P = ajustar60(Y, Wa, cols)
        E = Y[1:] - P
        out[nombre] = dict(b=b, P=P, val=np.abs(E[va]).mean(), prueba=np.abs(E[te]).mean(),
                           moran=np.mean([moran(e, W) for e in E[te]]))
    out["persistencia"] = np.abs(Y[1:][te] - Y[:-1][te]).mean()
    return dict(Y=Y, W=W, coords=coords, modelos=out)


# ------------------------------------------------------------------ cap. 61: agregación por bloques
def lambda61(sensor, hora):
    return 4.4 + 0.15 * sensor + 1.2 * np.sin(2 * np.pi * (hora - 6) / 24)


def escribir61(ruta, n=360_000, sensores=12, horas=240, bloque=30_000, semilla=61):
    rng = np.random.default_rng(semilla)
    with open(ruta, "w") as f:
        f.write("evento,sensor,segundo,valor\n")
        for ini in range(0, n, bloque):
            m = min(bloque, n - ini)
            s = rng.integers(sensores, size=m)
            seg = rng.integers(horas * 3600, size=m)          # tiempos desordenados
            v = rng.poisson(lambda61(s, seg // 3600))
            pd.DataFrame(dict(evento=np.arange(ini, ini + m), sensor=s, segundo=seg, valor=v)) \
                .to_csv(f, header=False, index=False)


def agregar_por_bloques(ruta, tam=23_000):
    parciales = []
    for chunk in pd.read_csv(ruta, chunksize=tam):
        chunk["hora"] = chunk.segundo // 3600
        a = chunk.groupby(["sensor", "hora"]).valor
        parciales.append(a.agg(["sum", "count"]))
    agg = pd.concat(parciales).groupby(level=[0, 1]).sum()
    agg["mean"] = agg["sum"] / agg["count"]
    return agg, len(parciales)


def combinar_varianza(A, B):
    """Estados (n, m, M2) combinables; un bloque vacío deja el otro intacto."""
    nA, mA, MA = A; nB, mB, MB = B
    if nA == 0:
        return B
    if nB == 0:
        return A
    n = nA + nB; d = mB - mA
    return (n, mA + d * nB / n, MA + MB + d * d * nA * nB / n)


def laboratorio61(tam=23_000, semilla=61):
    with tempfile.TemporaryDirectory() as tmp:
        ruta = os.path.join(tmp, "eventos.csv")
        escribir61(ruta, semilla=semilla)
        agg, nbloques = agregar_por_bloques(ruta, tam)
        ref = pd.read_csv(ruta)                               # sólo para la comprobación
        ref["hora"] = ref.segundo // 3600
        cen = ref.groupby(["sensor", "hora"]).valor.agg(["sum", "count"])
        assert (cen["sum"] == agg["sum"]).all() and (cen["count"] == agg["count"]).all()
        desordenados = int((np.diff(ref.segundo.to_numpy()) < 0).sum())
    return dict(agg=agg, bloques=nbloques, grupos=len(agg), n=int(agg["count"].sum()),
                suma=int(agg["sum"].sum()), media=agg["sum"].sum() / agg["count"].sum(),
                desordenados=desordenados)


# ------------------------------------------------------------------ cap. 62: despliegue
VERSION62, ESQUEMA62 = "cap62-ridge-v1", 1
RUTA62 = RAIZ / "datos" / "cap62_modelo.json"


def serie62(n=600, semilla=62):
    rng = np.random.default_rng(semilla)
    t = np.arange(n)
    return 42 + 4 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1.2, n)


def entrenar62(y, L=7, alphas=(0.1, 1, 10), corte=360, fin_val=480):
    mu, s = float(y[:corte].mean()), float(y[:corte].std())
    tg = np.arange(L, len(y))
    X = np.array([(y[i - L:i] - mu) / s for i in tg]); Z = (y[tg] - mu) / s
    A = np.column_stack([np.ones(len(X)), X])
    tr, va = tg < corte, (tg >= corte) & (tg < fin_val)
    cand = {}
    for a in alphas:
        P = a * np.eye(L + 1); P[0, 0] = 0
        w = np.linalg.solve(A[tr].T @ A[tr] + P, A[tr].T @ Z[tr])
        cand[a] = (float(np.abs(y[tg][va] - (mu + s * A[va] @ w)).mean()), w)
    a = min(cand, key=lambda k: cand[k][0])
    w = cand[a][1]
    modelo = dict(version=VERSION62, schema_version=ESQUEMA62, ventana=L, horizonte=1, corte=corte,
                  alpha=a, mean=mu, std=s, intercept=float(w[0]), weights=[float(v) for v in w[1:]],
                  orden="del más antiguo al más reciente")
    return modelo, {k: v[0] for k, v in cand.items()}, (tg, A)


def guardar62(modelo, ruta=RUTA62):
    texto = json.dumps(modelo, indent=2, ensure_ascii=False, sort_keys=True)
    Path(ruta).write_text(texto, encoding="utf-8")
    return hashlib.sha256(texto.encode()).hexdigest()


def validar62(modelo, solicitud):
    if not isinstance(solicitud, dict):
        raise ValueError("la solicitud debe ser un objeto JSON")
    if solicitud.get("schema_version") != modelo["schema_version"]:
        raise ValueError("versión de esquema incompatible")
    if solicitud.get("horizon", modelo["horizonte"]) != modelo["horizonte"]:
        raise ValueError("horizonte no disponible en este modelo")
    h = solicitud.get("history")
    if not isinstance(h, list) or len(h) != modelo["ventana"]:
        raise ValueError(f"history debe tener {modelo['ventana']} valores")
    x = np.array(h, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("history contiene valores no finitos")
    return x


def predecir62(modelo, history):
    x = (np.asarray(history, float) - modelo["mean"]) / modelo["std"]
    z = float(np.dot(x, modelo["weights"]) + modelo["intercept"])
    return modelo["mean"] + modelo["std"] * z


def servidor62(modelo, puerto=8765):
    class Manejador(BaseHTTPRequestHandler):
        def _json(self, codigo, obj):
            cuerpo = json.dumps(obj).encode()
            self.send_response(codigo)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers(); self.wfile.write(cuerpo)

        def do_POST(self):
            if self.path != "/predict":
                return self._json(404, {"error": "ruta desconocida"})
            try:
                largo = int(self.headers.get("Content-Length", 0))
                if largo > 10_000:
                    raise ValueError("solicitud demasiado grande")
                x = validar62(modelo, json.loads(self.rfile.read(largo)))
            except (ValueError, json.JSONDecodeError) as err:
                return self._json(400, {"error": str(err)})
            self._json(200, {"forecast": round(predecir62(modelo, x), 4), "horizon": modelo["horizonte"],
                             "model_version": modelo["version"]})

        def log_message(self, *args):
            pass

    return HTTPServer(("127.0.0.1", puerto), Manejador)


def solicitar62(cuerpo, puerto=8765):
    req = urllib.request.Request(f"http://127.0.0.1:{puerto}/predict", data=json.dumps(cuerpo).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


def laboratorio62(semilla=62, guardar=True):
    y = serie62(semilla=semilla)
    modelo, val, (tg, A) = entrenar62(y)
    huella = guardar62(modelo) if guardar else None
    cargado = json.loads(RUTA62.read_text(encoding="utf-8")) if guardar else modelo
    te = tg >= 480
    w = np.r_[modelo["intercept"], modelo["weights"]]
    matricial = modelo["mean"] + modelo["std"] * (A[te] @ w)
    recargado = np.array([predecir62(cargado, y[i - 7:i]) for i in tg[te]])
    return dict(y=y, modelo=modelo, val=val, huella=huella, t=tg[te], pred=recargado,
                mae=float(np.abs(y[tg[te]] - recargado).mean()),
                ingenuo=float(np.abs(y[480:] - y[473:593]).mean()),
                paridad=float(np.abs(recargado - matricial).max()))


def prueba_servicio62(modelo, puerto=8765):
    srv = servidor62(modelo, puerto)
    hilo = threading.Thread(target=srv.serve_forever, daemon=True); hilo.start()
    try:
        ok = solicitar62({"schema_version": 1, "history": [40, 41, 42, 43, 44, 45, 46]}, puerto)
        corta = solicitar62({"schema_version": 1, "history": [40, 41]}, puerto)
        vacia = solicitar62({"schema_version": 1, "history": []}, puerto)
        version = solicitar62({"schema_version": 2, "history": [40] * 7}, puerto)
    finally:
        srv.shutdown(); srv.server_close()
    return ok, corta, vacia, version


if __name__ == "__main__":
    import sys
    if "--serve" in sys.argv:
        m = json.loads(RUTA62.read_text(encoding="utf-8"))
        print("Sirviendo", m["version"], "en http://127.0.0.1:8765/predict (Ctrl+C para terminar)")
        servidor62(m).serve_forever()
    a = laboratorio58()
    print("Método               Desv. est.   ACF(1)   ACF(12)")
    for nom, v in (("Independiente", a["iid"]), ("Por bloques", a["bloques"]), ("Referencia retenida", a["referencia"])):
        print(f"{nom:20s} {v[0]:8.4f}  {v[1]:8.4f}  {v[2]:8.4f}")
    b = laboratorio59()
    print("Radio       Cobertura   Anchura     IS      Baja var.   Alta var.")
    for k, v in b["res"].items():
        print(f"{k:10s} {v['cobertura']:9.4f} {v['anchura']:10.4f} {v['IS']:8.4f} {v['baja']:10.4f} {v['alta']:11.4f}")
    c = laboratorio60()
    print("Modelo      MAE val.   MAE prueba   Moran medio (prueba)")
    for k in ("AR local", "STAR"):
        v = c["modelos"][k]
        print(f"{k:10s} {v['val']:8.4f} {v['prueba']:11.4f} {v['moran']:16.4f}")
    print(f"Persistencia {c['modelos']['persistencia']:18.4f}")
    bS = c["modelos"]["STAR"]["b"]
    print(f"STAR: c = {bS[0]:.4f}  phi = {bS[1]:.4f}  theta = {bS[2]:.4f}")
    d = laboratorio61()
    s0 = d["agg"].loc[(0, 0)]
    print(f"{d['bloques']} bloques  {d['grupos']} grupos  {d['n']} observaciones  suma {d['suma']}  media {d['media']:.4f}")
    print(f"sensor 0, hora 0: {int(s0['count'])} lecturas, suma {int(s0['sum'])}, media {s0['mean']:.4f}")
    print("paridad con la consulta centralizada: True")
    e = laboratorio62()
    print("MAE val.: " + "   ".join(f"alpha {k:g} -> {v:.5f}" for k, v in e["val"].items()))
    print(f"alpha = {e['modelo']['alpha']:g}   MAE prueba {e['mae']:.4f}   ingenuo estacional {e['ingenuo']:.4f}")
    print(f"paridad artefacto-matriz: {e['paridad']:.2e}   SHA-256 {e['huella'][:16]}...")
    ok, corta, vacia, version = prueba_servicio62(e["modelo"])
    print(f"POST válido -> {ok[0]}  forecast {ok[1]['forecast']}  versión {ok[1]['model_version']}")
    print(f"POST con 2 valores -> {corta[0]}  {corta[1]['error']}")

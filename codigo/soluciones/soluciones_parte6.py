"""Solucionario de los capítulos 35–42: ejercicios de programación.

Usa codigo/parte6/procesamiento_senales.py. Las señales son sintéticas; la
comparación contra la señal limpia sólo es posible en simulación.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import lfilter, freqz, firwin, periodogram, welch, csd, coherence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parte6"))
import procesamiento_senales as S                                 # noqa: E402

rmse = S.rmse
r4 = lambda v: round(float(v), 4)


# ------------------------------------------------------------------ cap. 35
def cap35():
    r = {}
    e = S.escalon35()
    r["35.12"] = {M: (round(v["rmse"], 3), round(v["sd_pre"], 3), v["retardo"]) for M, v in e["filtros"].items()}
    fs, N, q = 100, 1000, 4
    t = np.arange(N) / fs
    x = np.cos(2 * np.pi * 7 * t) + np.cos(2 * np.pi * 30 * t)
    def amp(z, fz, f0):
        n = len(z); A = np.abs(np.fft.rfft(z)) * 2 / n
        return A[int(round(f0 * n / fz))]
    sin = x[::q]
    h = firwin(101, 10, fs=fs)
    con = lfilter(h, [1.0], x)[::q][26:]               # tras el transitorio (≈ 101/4 muestras)
    con = con[:len(con) // 25 * 25]                    # número entero de ciclos a 25 Hz
    r["35.13"] = ((r4(amp(sin, 25, 7)), r4(amp(sin, 25, 5))), (r4(amp(con, 25, 7)), float(amp(con, 25, 5))))
    rng = np.random.default_rng(3513)
    presente = rng.random(600) >= 0.12
    presente[250:270] = False
    marcas = np.flatnonzero(presente)
    saltos = np.diff(marcas)
    r["35.14"] = (len(marcas), 600 - len(marcas), int(np.sum(saltos > 1)), int(saltos.max()))
    return r


# ------------------------------------------------------------------ cap. 36
def cap36():
    r = {}
    N, fs = 255, 63.0
    n = np.arange(N)
    x = 2 + 3 * np.cos(2 * np.pi * 20 * n / N) + 1.5 * np.sin(2 * np.pi * 127 * n / N)
    A = S.amplitud_unilateral(x)                       # N impar: todos los bins positivos se duplican
    f = np.fft.rfftfreq(N, 1 / fs)
    r["36.11"] = ((r4(A[0]), r4(A[20]), r4(A[127])), (0.0, r4(f[20]), r4(f[127])))
    v = S.ventanas36()
    r["36.12"] = {Nn: [(r4(fp), r4(d["X"][np.argmin(abs(d["f"] - fp))])) for fp in d["picos"]] for Nn, d in v.items()}
    t = np.arange(240)
    x = 0.05 * t + 2 * np.cos(2 * np.pi * t / 12)
    X = np.column_stack([np.ones(240), t])
    xd = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    Ax, Ad = S.amplitud_unilateral(x), S.amplitud_unilateral(xd)
    r["36.13"] = ((r4(Ax[0]), r4(Ax[1]), r4(Ax[20])), (r4(Ad[1]), r4(Ad[20])))
    return r


# ------------------------------------------------------------------ cap. 37
def cap37():
    r = {}
    out = {}
    for a in (0.3, 0.7, 0.95):
        b, den = [1 - a], [1.0, -a]
        y = lfilter(b, den, np.ones(200))
        h = lfilter(b, den, np.r_[1.0, np.zeros(999)])
        out[a] = (int(np.argmax(y >= 0.9)), r4((1 - a) / (1 + a)), r4(h @ h))
    r["37.11"] = out
    rr, w0 = 0.85, np.pi / 3
    den = [1.0, -2 * rr * np.cos(w0), rr * rr]
    h = lfilter([1.0], den, np.r_[1.0, np.zeros(5)])
    w, H = freqz([1.0], den, worN=2048)
    r["37.12"] = (np.round(np.roots(den), 5).tolist(), np.round(h, 6).tolist(), r4(np.abs(H).max()))
    A = np.diag([0.5, 1.2]); B = np.array([1.0, 0.0]); C = np.array([1.0, 0.0])
    x = np.array([0.0, 1.0]); u = np.r_[1.0, np.zeros(5)]; ys, oc = [], []
    for k in range(6):
        x = A @ x + B * u[k]
        ys.append(C @ x); oc.append(x[1])
    r["37.13"] = (np.round(ys, 4).tolist(), np.round(oc, 4).tolist())
    return r


# ------------------------------------------------------------------ cap. 38
def cap38():
    r = {}
    fs, N = 64, 2048
    rng = np.random.default_rng(38)
    t = np.arange(N) / fs
    x = 2 * np.cos(2 * np.pi * 5 * t) + rng.normal(0, 0.8, N)
    x = x - x.mean()
    out, banda = {}, {}
    f, p = periodogram(x, fs=fs, window="boxcar", detrend=False)
    m = (f >= 4) & (f <= 6)
    banda["periodograma"] = r4(p[m].sum() * (f[1] - f[0]))
    for L in (128, 256, 512):
        fw, pw = welch(x, fs=fs, window="hann", nperseg=L, noverlap=L // 2, detrend=False)
        df = fw[1] - fw[0]
        out[L] = (1 + (N - L) // (L // 2), df, r4(pw.sum() * df), float(fw[pw.argmax()]))
        m = (fw >= 4) & (fw <= 6)
        banda[f"Welch {L}"] = r4(pw[m].sum() * df)
    r["38.12"] = out
    r["38.13"] = banda
    rng = np.random.default_rng(3814)
    X = lfilter([1.0], [1.0, -0.6], rng.standard_normal(4096 + 2))
    Y = X[:-2] + 0.7 * rng.standard_normal(4096)
    X = X[2:]
    fc, C = coherence(X, Y, fs=1.0, nperseg=256)
    fz, Pxy = csd(X, Y, fs=1.0, nperseg=256)
    ix = (fz > 0.02) & (fz < 0.2)
    pend = np.polyfit(fz[ix], np.unwrap(np.angle(Pxy[ix])), 1)[0]
    r["38.14"] = (r4(C[fc <= 0.05].mean()), r4(C[fc >= 0.4].mean()), r4(-pend / (2 * np.pi)))
    b = S.ruptura38()
    r["38.15"] = {k: float(v["baja"]) for k, v in b.items()}
    return r


# ------------------------------------------------------------------ cap. 39
def rmse_logpsd(f, b, s2, S0):
    return r4(np.sqrt(np.mean((np.log(S.espectro_ar(f, b, s2)) - np.log(S0)) ** 2)))


def cap39():
    r = {}
    rr, f0 = 0.93, 0.14
    phi = np.array([2 * rr * np.cos(2 * np.pi * f0), -rr * rr])
    rng = np.random.default_rng(39)
    x = lfilter([1.0], np.r_[1.0, -phi], rng.standard_normal(2048 + 256))[256:]
    x = x - x.mean()
    f = np.linspace(0, 0.5, 513)
    S0 = S.espectro_ar(f, phi, 1.0)
    out = {}
    for p in (1, 2, 8):
        b, s2 = S.yule_walker(x, p)
        Sp = S.espectro_ar(f, b, s2)
        rad = np.abs(np.roots(np.r_[1.0, -b])).max()
        out[p] = (r4(f[Sp.argmax()]), rmse_logpsd(f, b, s2, S0), r4(rad))
    r["39.11"] = out
    rng = np.random.default_rng(3912)
    e = rng.standard_normal(2049)
    x = e[1:] - 0.9 * e[:-1]
    S0 = np.abs(1 - 0.9 * np.exp(-2j * np.pi * f)) ** 2
    out = {}
    for p in (1, 2, 8):
        b, s2 = S.yule_walker(x - x.mean(), p)
        out[p] = (r4(S.espectro_ar(np.array([0.0]), b, s2)[0]), rmse_logpsd(f, b, s2, S0))
    r["39.12"] = (r4(S0[0]), r4(S0[-1]), out)
    rng = np.random.default_rng(3913)
    x = lfilter([1.0], np.r_[1.0, -phi], rng.standard_normal(1256))[256:]
    def un_paso(b, mu, lo, hi):
        p = len(b)
        pred = np.array([mu + b @ (x[t - p:t][::-1] - mu) for t in range(lo, hi)])
        return rmse(x[lo:hi] - pred)
    val = {}
    for p in (1, 2, 4, 8, 12):
        mu = x[:600].mean(); b, _ = S.yule_walker(x[:600] - mu, p)
        val[p] = un_paso(b, mu, 600, 800)
    g = min(val, key=val.get)
    mu = x[:800].mean(); b, _ = S.yule_walker(x[:800] - mu, g)
    r["39.13"] = ({p: r4(v) for p, v in val.items()}, g, r4(un_paso(b, mu, 800, 1000)))
    return r


# ------------------------------------------------------------------ cap. 40
def wiener_fir(y, s, M, lo, hi, coef=None):
    idx = np.arange(max(lo, M - 1), hi)
    X = np.column_stack([np.ones(len(idx)), y[idx[:, None] - np.arange(M)]])
    if coef is None:
        coef = np.linalg.lstsq(X, s[idx], rcond=None)[0]
    return coef, rmse(X @ coef - s[idx]), idx


def cap40():
    r = {}
    rng = np.random.default_rng(4011)
    n = 1500
    s = lfilter([1.0], [1.0, -0.85], rng.normal(0, 0.5, n + 300))[300:]
    v = rng.normal(0, 1.0, n)
    y = s + v
    val = {M: wiener_fir(y, s, M, 0, 700)[0] for M in (2, 5, 12)}
    rv = {M: r4(wiener_fir(y, s, M, 700, 1000, c)[1]) for M, c in val.items()}
    g = min(rv, key=rv.get)
    c, _, _ = wiener_fir(y, s, g, 0, 1000)
    r["40.11"] = (rv, g, r4(wiener_fir(y, s, g, 1000, 1500, c)[1]))
    out = {}
    for k in (1, 2, 3):
        yk = s + np.r_[v[:1000], k * v[1000:]]
        out[k] = (r4(wiener_fir(yk, s, g, 1000, 1500, c)[1]), r4(rmse(yk[1000:] - s[1000:])))
    r["40.12"] = out
    rng = np.random.default_rng(4013)
    s = lfilter([1.0], [1.0, -0.85], rng.normal(0, 0.5, n + 300))[300:]
    y = s + rng.normal(0, 1.0, n)
    ref = s + np.random.default_rng(4014).normal(0, 0.3, n)
    out = {}
    for nom, objetivo in (("señal limpia", s), ("referencia", ref)):
        c, _, _ = wiener_fir(y, objetivo, 5, 0, 1000)
        _, e_s, _ = wiener_fir(y, s, 5, 1000, 1500, c)
        _, e_r, _ = wiener_fir(y, ref, 5, 1000, 1500, c)
        out[nom] = (r4(e_s), r4(e_r))
    r["40.13"] = out
    return r


# ------------------------------------------------------------------ cap. 41
def cap41():
    r = {}
    base = S.cap41()
    x, y = base["x"], base["y"]
    out = {}
    for Q in (0.01, 0.09, 0.5):
        Mf, P = S.kalman_nivel(y, Q, 1.0)
        out[Q] = (r4(rmse(Mf - x)), r4(np.mean(np.abs(x - Mf) <= 1.96 * np.sqrt(P))), r4(P[99]))
    r["41.11"] = out
    rng = np.random.default_rng(4112)
    n, Q = 300, 0.09
    x = np.cumsum(rng.normal(0, np.sqrt(Q), n))
    Y = np.column_stack([x + rng.normal(0, 1, n), x + rng.normal(0, 2, n)])
    Y[60:80, 0] = np.nan; Y[160:180, 1] = np.nan; Y[250:260] = np.nan
    def filtra(Y, Rs):
        m, p, M, Pv = 0.0, 0.0, [], []
        for fila in Y:
            p = p + Q
            ok = np.isfinite(fila)
            if ok.any():
                prec = 1 / p + np.sum(1 / Rs[ok])
                m = (m / p + np.sum(fila[ok] / Rs[ok])) / prec; p = 1 / prec
            M.append(m); Pv.append(p)
        return np.array(M), np.array(Pv)
    out = {}
    for nom, Yk, Rs in (("sensor 1", Y[:, :1], np.array([1.0])), ("ambos", Y, np.array([1.0, 4.0]))):
        Mf, P = filtra(Yk, Rs)
        out[nom] = (r4(rmse(Mf - x)), r4(np.mean(np.abs(x - Mf) <= 1.96 * np.sqrt(P))))
    r["41.12"] = out
    k = S.suavizador41()
    r["41.13"] = (r4(k["rmse_f"]), r4(k["rmse_s"]), r4(k["var_f"]), r4(k["var_s"]))
    return r


# ------------------------------------------------------------------ cap. 42
def kalman_tendencia(y, Q=(0.05, 0.002), R=0.36):
    F = np.array([[1.0, 1.0], [0.0, 1.0]]); H = np.array([1.0, 0.0]); Qm = np.diag(Q)
    m = np.array([y[0], 0.0]); P = np.diag([1.0, 1.0]); out = []
    for z in y:
        m = F @ m; P = F @ P @ F.T + Qm
        Sk = H @ P @ H + R; K = P @ H / Sk
        m = m + K * (z - H @ m); P = P - np.outer(K, H @ P)
        out.append(m[0])
    return np.array(out)


def cap42():
    r = {}
    base = S.cap42()
    y, tend = base["y"], base["tend"]
    ix = np.arange(11, len(y))
    out = {}
    for lam in (100, 1600, 10000):
        tau = S.hp(y, lam)
        ext = np.array([S.hp(y[:k], lam)[-1] for k in range(12, len(y) + 1)])
        out[lam] = (r4(rmse(tau[ix] - tend[ix])), r4(rmse(ext - tend[ix])), r4(np.mean(np.abs(tau[ix] - ext))))
    r["42.11"] = out
    rng = np.random.default_rng(4212)
    t = np.arange(120)
    tr = 20 + 0.15 * t + 5 * (t >= 70)
    y = tr + rng.normal(0, 0.6, 120)
    tau = S.hp(y)
    ext = np.array([S.hp(y[:k])[-1] for k in range(12, 121)])
    rev = tau[ix] - ext
    r["42.12"] = (len(ix), r4(np.mean(np.abs(rev))), r4(np.max(np.abs(rev))))
    kf = kalman_tendencia(y)
    r["42.13"] = (r4(rmse(ext - tr[ix])), r4(rmse(kf[ix] - tr[ix])), r4(rmse(tau[ix] - tr[ix])))
    return r


if __name__ == "__main__":
    for f in (cap35, cap36, cap37, cap38, cap39, cap40, cap41, cap42):
        for k, v in f().items():
            print(k, v)

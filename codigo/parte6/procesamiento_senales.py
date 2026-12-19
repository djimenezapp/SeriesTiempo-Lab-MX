"""Parte VI: procesamiento digital de señales temporales (capítulos 35–43).

Muestreo y aliasing, DFT/FFT, transformada Z, densidad espectral, Yule–Walker,
Wiener, Kalman, Hodrick–Prescott y wavelet de Haar. Semilla = número de capítulo.

Ejecutar:  python procesamiento_senales.py      (imprime los resultados de los caps. 35–43)
"""
import numpy as np
from scipy.linalg import toeplitz
from scipy.signal import lfilter, freqz, periodogram, welch
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


# ================================================================ cap. 35
def cap35():
    t = np.arange(10) / 10                             # 1 s a 10 Hz
    a, b = np.cos(2 * np.pi * 3 * t), np.cos(2 * np.pi * 7 * t)
    assert np.allclose(a, b)                           # 7 Hz es alias de 3 Hz
    n, M = 240, 5
    rng = np.random.default_rng(35)
    k = np.arange(n)
    s = np.sin(2 * np.pi * k / 40)                     # componente limpia
    x = s + rng.normal(0, 0.55, n)
    suave = lfilter(np.ones(M) / M, [1.0], x)          # media causal de 5
    ix = np.arange(M - 1, n)                           # ventanas completas
    return dict(x=x, s=s, suave=suave, ix=ix,
                rmse_obs=rmse(x[ix] - s[ix]), rmse_fil=rmse(suave[ix] - s[ix]))


# ================================================================ cap. 36
def amplitud_unilateral(x):
    N = len(x)
    A = np.abs(np.fft.rfft(x)) / N
    A[1:-1 if N % 2 == 0 else None] *= 2               # DC (y Nyquist si N par) sin duplicar
    return A


def cap36():
    fs, N = 64, 256
    t = np.arange(N) / fs
    x = 2 + 3 * np.cos(2 * np.pi * 5 * t) + 1.5 * np.sin(2 * np.pi * 12 * t)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(N, 1 / fs)
    A = amplitud_unilateral(x)
    rec = np.fft.irfft(X, n=N)
    Xc = np.fft.fft(x)
    fuga = np.cos(2 * np.pi * 5.3 * t)
    w = np.hanning(N)
    A_rect = amplitud_unilateral(fuga)
    A_hann = np.abs(np.fft.rfft(fuga * w)) / w.sum(); A_hann[1:-1] *= 2
    return dict(f=f, A=A, bins={k: A[k] for k in (0, 20, 48)},
                energia_t=float(x @ x), energia_f=float(np.sum(np.abs(Xc) ** 2) / N),
                err_rec=float(np.max(np.abs(rec - x))), A_rect=A_rect, A_hann=A_hann)


# ================================================================ cap. 37
def cap37():
    a, b = np.array([1.0, -0.8]), np.array([0.2])
    h = lfilter(b, a, np.r_[1.0, np.zeros(39)])
    assert np.allclose(h, 0.2 * 0.8 ** np.arange(40))
    w, H = freqz(b, a, worN=512, include_nyquist=True)
    return dict(h=h, w=w, H=H, polo=np.roots(a)[0], g0=abs(H[0]), gpi=abs(H[-1]),
                energia=float(h @ h))


# ================================================================ cap. 38
def cap38():
    fs, N = 64, 2048
    rng = np.random.default_rng(38)
    t = np.arange(N) / fs
    x = 2 * np.cos(2 * np.pi * 5 * t) + rng.normal(0, 0.8, N)
    x = x - x.mean()
    f, p = periodogram(x, fs=fs, window="boxcar", detrend=False)
    fw, pw = welch(x, fs=fs, window="hann", nperseg=256, noverlap=128, detrend=False)
    assert np.isclose(p.sum() * fs / N, np.mean(x * x))
    return dict(f=f, p=p, fw=fw, pw=pw, ms=float(np.mean(x * x)),
                int_p=float(p.sum() * fs / N), int_w=float(pw.sum() * (fw[1] - fw[0])),
                pico_p=f[p.argmax()], pico_w=fw[pw.argmax()],
                segmentos=1 + (N - 256) // 128)


# ================================================================ cap. 39
def yule_walker(x, p):
    n = len(x)
    g = np.array([x[j:] @ x[:n - j] / n for j in range(p + 1)])   # divide por n
    b = np.linalg.solve(toeplitz(g[:-1]), g[1:])
    return b, float(g[0] - b @ g[1:])


def espectro_ar(f, b, s2):
    """PSD bilateral en ciclos por muestra de un AR con coeficientes b."""
    den = np.abs(1 - np.exp(-2j * np.pi * f[:, None] * np.arange(1, len(b) + 1)) @ b) ** 2
    return s2 / den


def cap39():
    r, f0 = 0.93, 0.14
    phi = np.array([2 * r * np.cos(2 * np.pi * f0), -r * r])
    rng = np.random.default_rng(39)
    x = lfilter([1.0], np.r_[1.0, -phi], rng.standard_normal(2048 + 256))[256:]
    x = x - x.mean()
    b, s2 = yule_walker(x, 2)
    f = np.linspace(0, 0.5, 513)                       # rejilla de 1/1024 ciclos
    S = espectro_ar(f, b, s2); S[1:-1] *= 2            # unilateral
    S0 = espectro_ar(f, phi, 1.0); S0[1:-1] *= 2
    fw, pw = welch(x, fs=1.0, window="hann", nperseg=256)
    return dict(b=b, s2=s2, modulo=float(np.sqrt(-b[1])), f=f, S=S, S0=S0, fw=fw, pw=pw,
                pico=f[S.argmax()], pico0=f[S0.argmax()], pico_w=fw[pw.argmax()])


# ================================================================ cap. 40
def cap40(M=5):
    n = 1200
    rng = np.random.default_rng(40)
    s = lfilter([1.0], [1.0, -0.85], rng.normal(0, 0.5, n + 300))[300:]
    y = s + rng.normal(0, 1.0, n)
    idx = np.arange(M - 1, n)
    X = y[idx[:, None] - np.arange(M)]                 # presente y M−1 pasados
    train = idx < 600
    Xm = np.column_stack([np.ones(len(idx)), X])
    coef = np.linalg.lstsq(Xm[train], s[idx[train]], rcond=None)[0]
    pred = Xm @ coef
    te = ~train
    tabla = {"Medición sin filtrar": rmse(y[idx[te]] - s[idx[te]]),
             "Media móvil causal de cinco": rmse(X[te].mean(1) - s[idx[te]]),
             "Wiener FIR entrenado": rmse(pred[te] - s[idx[te]])}
    return dict(s=s, y=y, idx=idx, pred=pred, coef=coef, tabla=tabla)


# ================================================================ cap. 41
def kalman_nivel(y, Q, R, m=0.0, p=0.0):
    M, P = [], []
    for z in y:
        pm = p + Q; mm = m                             # predicción
        if np.isfinite(z):                             # actualización (forma de Joseph)
            K = pm / (pm + R)
            m = mm + K * (z - mm)
            p = (1 - K) ** 2 * pm + K * K * R
        else:
            m, p = mm, pm
        M.append(m); P.append(p)
    return np.array(M), np.array(P)


def cap41():
    Q, R = 0.09, 1.0
    rng = np.random.default_rng(41)
    x = np.cumsum(rng.normal(0, np.sqrt(Q), 240))
    y = x + rng.normal(0, np.sqrt(R), 240)
    y[80:100] = np.nan; y[170:180] = np.nan
    M, P = kalman_nivel(y, Q, R)
    ultima = np.empty(240); cur = 0.0
    for i, z in enumerate(y):
        if np.isfinite(z):
            cur = z
        ultima[i] = cur
    return dict(x=x, y=y, M=M, P=P, rmse_k=rmse(M - x), rmse_u=rmse(ultima - x),
                cobertura=100 * float(np.mean(np.abs(x - M) <= 1.96 * np.sqrt(P))))


# ================================================================ cap. 42
def hp(y, lam=1600.0):
    n = len(y)
    D = diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2],
              shape=(n - 2, n), format="csc")
    return spsolve(eye(n, format="csc") + lam * (D.T @ D), y)


def cap42():
    n = 120; t = np.arange(n)
    tend = 20 + np.where(t <= 70, 0.15 * t, 0.15 * 70 + 0.39 * (t - 70))
    rng = np.random.default_rng(42)
    y = tend + 2 * np.sin(2 * np.pi * t / 16) + rng.normal(0, 0.6, n)
    tau = hp(y)
    extremo = np.array([hp(y[:k])[-1] for k in range(12, n + 1)])
    ix = np.arange(11, n)                              # 109 instantes comunes
    rev = tau[ix] - extremo
    return dict(y=y, tend=tend, tau=tau, extremo=extremo, ix=ix,
                rmse_bil=rmse(tau[ix] - tend[ix]), rmse_ext=rmse(extremo - tend[ix]),
                rev_media=float(np.mean(np.abs(rev))), rev_max=float(np.max(np.abs(rev))), rev=rev)


# ================================================================ cap. 43
def haar(x, J):
    a = np.asarray(x, float).copy(); detalles = []
    for _ in range(J):
        u, v = a[::2], a[1::2]
        detalles.append((u - v) / np.sqrt(2))
        a = (u + v) / np.sqrt(2)
    return a, detalles


def haar_inv(a, detalles):
    for d in reversed(detalles):
        z = np.empty(2 * len(a))
        z[::2] = (a + d) / np.sqrt(2)
        z[1::2] = (a - d) / np.sqrt(2)
        a = z
    return a


def cap43():
    s = np.r_[np.ones(128), 3 * np.ones(192), -np.ones(192)]
    s[400:416] += 1.5                                  # pulso
    rng = np.random.default_rng(43)
    x = s + rng.normal(0, 0.7, 512)
    a, ds = haar(x, 5)
    energia = float(a @ a + sum(d @ d for d in ds))
    sigma = np.median(np.abs(ds[0] - np.median(ds[0]))) / 0.67449
    lam = sigma * np.sqrt(2 * np.log(len(x)))          # umbral universal
    suaves = [np.sign(d) * np.maximum(np.abs(d) - lam, 0) for d in ds]
    z = haar_inv(a, suaves)
    assert np.allclose(haar_inv(a, ds), x)
    return dict(s=s, x=x, z=z, d1=ds[0], energia=energia, energia_x=float(x @ x), umbral=lam,
                rmse_obs=rmse(x - s), rmse_haar=rmse(z - s))


if __name__ == "__main__":
    r = cap35(); print(f"Cap. 35  RMSE observado {r['rmse_obs']:.4f}  filtrado {r['rmse_fil']:.4f}")
    r = cap36(); print("Cap. 36  amplitudes", {k: round(v, 4) for k, v in r["bins"].items()},
                       f" energía {r['energia_t']:.4f} / {r['energia_f']:.4f}  error rec. {r['err_rec']:.1e}")
    r = cap37(); print(f"Cap. 37  polo {r['polo']:.2f}  ganancia 0: {r['g0']:.4f}  pi: {r['gpi']:.4f}  h[:5] {r['h'][:5].round(5)}  energía {r['energia']:.5f}")
    r = cap38(); print(f"Cap. 38  media cuadrática {r['ms']:.4f}  integral periodograma {r['int_p']:.4f}  integral Welch {r['int_w']:.4f}  picos {r['pico_p']} / {r['pico_w']} Hz  segmentos {r['segmentos']}")
    r = cap39(); print(f"Cap. 39  YW {r['b'].round(4)}  s2 {r['s2']:.4f}  módulo {r['modulo']:.4f}  picos AR {r['pico']:.4f} teórico {r['pico0']:.4f} Welch {r['pico_w']:.4f}")
    r = cap40(); print("Cap. 40  coef", r["coef"].round(4)); [print(f"   {k:28s} {v:.4f}") for k, v in r["tabla"].items()]
    r = cap41(); print(f"Cap. 41  RMSE Kalman {r['rmse_k']:.4f}  última medición {r['rmse_u']:.4f}  P[79] {r['P'][79]:.4f}  P[99] {r['P'][99]:.4f}  P[100] {r['P'][100]:.4f}  cobertura {r['cobertura']:.2f} %")
    r = cap42(); print(f"Cap. 42  RMSE bilateral {r['rmse_bil']:.4f}  extremo {r['rmse_ext']:.4f}  revisión media {r['rev_media']:.4f}  máx {r['rev_max']:.4f}")
    r = cap43(); print(f"Cap. 43  energía {r['energia_x']:.4f} / {r['energia']:.4f}  umbral {r['umbral']:.4f}  RMSE {r['rmse_obs']:.4f} -> {r['rmse_haar']:.4f}")


# ======================================================= v0.19: experimentos nuevos
def escalon35(semilla=3511, n=200, n0=100, A=5.0, sigma=0.8, ventanas=(3, 11)):
    """Escalón con ruido y medias causales: dispersión, RMSE y retardo a la mitad."""
    rng = np.random.default_rng(semilla)
    s = A * (np.arange(n) >= n0)
    x = s + rng.normal(0, sigma, n)
    r = dict(x=x, s=s, n0=n0, filtros={})
    for M in ventanas:
        y = lfilter(np.ones(M) / M, [1.0], x)
        limpio = lfilter(np.ones(M) / M, [1.0], s)
        r["filtros"][M] = dict(y=y, sd_pre=float(np.std(y[10:90])),        # índices 10–89
                               rmse=rmse(y[10:] - s[10:]),
                               retardo=int(np.argmax(limpio[n0:] >= A / 2)))
    return r


def ventanas36():
    """Ganancia coherente y ENBW; dos tonos de 10 y 10.5 Hz con Hann y dos duraciones."""
    from scipy.signal import get_window, find_peaks
    N = 64
    for w in (np.ones(N), np.hanning(N)):          # Hann simétrica
        Gc, Beq = w.sum() / N, N * (w * w).sum() / w.sum() ** 2
    assert np.isclose(Gc, (N - 1) / (2 * N)) and np.isclose(Beq, 3 * N / (2 * (N - 1)))
    fs, r = 100.0, {}
    for N in (100, 800):
        t = np.arange(N) / fs
        x = np.cos(2 * np.pi * 10 * t) + 0.75 * np.cos(2 * np.pi * 10.5 * t)
        w = np.hanning(N)
        X = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()   # misma normalización de ganancia
        f = np.fft.rfftfreq(N, 1 / fs)
        banda = (f >= 8) & (f <= 12.5)
        picos, _ = find_peaks(X[banda], height=0.2)
        r[N] = dict(f=f, X=X, picos=f[banda][picos])
    return r


def ruptura38(semilla=3813, fs=64, N=2048, sigma=1.0, salto=4.0):
    """Periodogramas de ruido, ruido con escalón a la mitad y diferencias."""
    rng = np.random.default_rng(semilla)
    e = rng.normal(0, sigma, N)
    x = e + salto * (np.arange(N) >= N // 2)
    out = {}
    for nombre, z in (("ruido", e), ("salto", x), ("diferencias", np.diff(x))):
        f, p = periodogram(z - z.mean(), fs=fs, window="boxcar", detrend=False)
        df = f[1] - f[0]
        out[nombre] = dict(f=f, p=p, baja=float(p[(f > 0) & (f <= 0.5)].sum() * df))
    return out


def rts_nivel(y, Q, R, m0=0.0, p0=0.0):
    """Filtro de Kalman y suavizador RTS para el nivel local."""
    M, P = kalman_nivel(y, Q, R, m0, p0)
    Ms, Ps = M.copy(), P.copy()
    for t in range(len(y) - 2, -1, -1):
        pp = P[t] + Q                                   # P_{t+1|t}
        J = P[t] / pp if pp > 0 else 0.0
        Ms[t] = M[t] + J * (Ms[t + 1] - M[t])
        Ps[t] = P[t] + J * J * (Ps[t + 1] - pp)
    return M, P, Ms, Ps


def suavizador41(semilla=4113, n=240, Q=0.09, R=1.0):
    rng = np.random.default_rng(semilla)
    x = np.cumsum(rng.normal(0, np.sqrt(Q), n))
    y = x + rng.normal(0, np.sqrt(R), n)
    M, P, Ms, Ps = rts_nivel(y, Q, R)
    return dict(x=x, y=y, M=M, P=P, Ms=Ms, Ps=Ps, rmse_f=rmse(M - x), rmse_s=rmse(Ms - x),
                var_f=float(P.mean()), var_s=float(Ps.mean()))

import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, TEXTO2, guardar, nota

rng = np.random.default_rng(7); t = np.arange(72); m = 12
y = pd.Series(100 + .7 * t + 12 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 72),
              index=pd.date_range("2021-01-01", periods=72, freq="MS"))
w = np.r_[.5, np.ones(m - 1), .5] / m
T = np.full(72, np.nan); T[6:-6] = np.convolve(y, w, "valid")
d = y.to_numpy() - T
perfil = np.array([np.nanmean(d[t % m == j]) for j in range(m)]); perfil -= perfil.mean()
S = perfil[t % m]; R = y.to_numpy() - T - S
fig, ax = plt.subplots(4, 1, figsize=(7.0, 6.0), sharex=True)
for a, v, tit, c in [(ax[0], y.to_numpy(), "Serie observada", AZUL), (ax[1], T, "Tendencia (media móvil 2×12)", NARANJA),
                     (ax[2], S, "Estacionalidad (perfil de suma cero)", AZUL), (ax[3], R, "Residuo", TEXTO2)]:
    a.plot(y.index, v, color=c); a.set_title(tit, fontsize=9.5)
ax[0].plot(y.index, T, color=NARANJA, lw=1, ls="--")
ax[3].axhline(0, color=TEXTO2, lw=0.6)
ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
nota(fig, "Serie simulada; los extremos de tendencia y residuo quedan ausentes")
fig.tight_layout(); guardar(fig, "cap07", "fig01_descomposicion")

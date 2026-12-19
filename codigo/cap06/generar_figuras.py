import sys, numpy as np, matplotlib.pyplot as plt, matplotlib.dates as mdates
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO, TEXTO2, guardar, nota, serie_laboratorio

s = serie_laboratorio()
# Fig 6.1: gráfica estacional y diagrama de rezago 1 (años en una sola rampa azul)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.4, 1]})
años = sorted(set(s.index.year))
tonos = ["#b9d6f6", "#86b8ee", "#4f97e6", "#257de0", "#1a4f8f"]
for a, c in zip(años, tonos):
    x = s[s.index.year == a]
    ax[0].plot(x.index.month, x.values, color=c, lw=1.4)
    ax[0].text(12.2, x.values[-1], str(a), color=c if a != años[0] else TEXTO2, fontsize=7.5, va="center")
ax[0].set_xticks(range(1, 13)); ax[0].set_xlim(0.7, 13.2)
ax[0].set_xlabel("mes"); ax[0].set_ylabel("nivel"); ax[0].set_title("(a) Gráfica estacional")
ax[1].plot(s.shift(1), s, "o", color=AZUL, ms=4, alpha=0.8)
lo, hi = s.min() - 2, s.max() + 2
ax[1].plot([lo, hi], [lo, hi], color=TEXTO2, lw=0.8, ls="--")
ax[1].set_xlabel(r"nivel anterior $y_{t-1}$"); ax[1].set_ylabel(r"nivel actual $y_t$")
ax[1].set_title("(b) Diagrama de rezago 1")
nota(fig, "Serie simulada")
fig.tight_layout(); guardar(fig, "cap06", "fig01_estacional_rezago")

# Fig 6.2: pronóstico con banda ilustrativa
hist, fut = s.iloc[:-12], s.iloc[-12:]
err = hist.diff(12).dropna()
punto = hist.iloc[-12:].to_numpy() + err.mean(); sig = err.std(ddof=1)
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.plot(hist.index, hist, color=AZUL, label="Entrenamiento")
ax.plot(fut.index, fut, color=TEXTO, lw=1.6, label="Prueba observada")
ax.plot(fut.index, punto, color=NARANJA, ls="--", lw=1.6, label="Pronóstico")
ax.fill_between(fut.index, punto - 1.96 * sig, punto + 1.96 * sig, color=NARANJA, alpha=0.15, lw=0,
                label="Banda ilustrativa")
ax.axvline(fut.index[0] - np.timedelta64(15, "D"), color=TEXTO2, lw=0.8, ls=":")
ax.set_ylabel("nivel"); ax.legend(loc="upper left", ncol=2, fontsize=8)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
nota(fig, "Serie simulada"); fig.tight_layout(); guardar(fig, "cap06", "fig02_pronostico")

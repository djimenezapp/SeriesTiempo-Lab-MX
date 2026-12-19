import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, TEXTO2, guardar, nota

rng = np.random.default_rng(9); t = np.arange(72)
y = np.exp(3 + .025 * t + .15 * np.sin(2 * np.pi * t / 12) + rng.normal(0, .07, 72))
fig, ax = plt.subplots(2, 1, figsize=(7.0, 4.0), sharex=True)
ax[0].plot(t, y, color=AZUL); ax[0].set_ylabel("nivel"); ax[0].set_title("(a) Escala original: la amplitud crece con el nivel")
ax[1].plot(t, np.log(y), color=NARANJA); ax[1].set_ylabel("logaritmo"); ax[1].set_title("(b) Escala logarítmica: amplitud aproximadamente constante")
for a in ax: a.axvline(59.5, color=TEXTO2, lw=0.8, ls=":")
ax[0].text(60.5, y.max(), "prueba", fontsize=8, color=TEXTO2, va="top")
ax[1].set_xlabel("mes"); nota(fig, "Serie simulada"); fig.tight_layout(); guardar(fig, "cap09", "fig01_logaritmo")

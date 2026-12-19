import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, TEXTO2, REJILLA, guardar, nota
from cap12_ejemplos import acf, pacf_yw
rng = np.random.default_rng(12); n = 600; e = rng.normal(size=n + 1)
ar = np.zeros(n)
for t in range(1, n): ar[t] = .7 * ar[t - 1] + e[t]
ma = e[1:] + .7 * e[:-1]
K = 15; k = np.arange(1, K + 1); band = 1.96 / np.sqrt(n)
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True)
for i, (x, nom, c) in enumerate([(ar, "AR(1), φ = 0.7", AZUL), (ma, "MA(1), θ = 0.7", NARANJA)]):
    for j, (f, lab) in enumerate([(acf, "ACF"), (pacf_yw, "PACF")]):
        r = f(x, K)[1:]; a = ax[i, j]
        a.axhspan(-band, band, color=REJILLA, zorder=0); a.axhline(0, color=TEXTO2, lw=0.8)
        a.vlines(k, 0, r, color=c, lw=2); a.plot(k, r, "o", color=c, ms=3.5)
        a.set_title(f"{nom}: {lab}", fontsize=9.5); a.set_ylim(-0.45, 1.0)
        if i == 1: a.set_xlabel("rezago k")
nota(fig, "Procesos simulados (n = 600); banda gris ±1.96/√n")
fig.tight_layout(); guardar(fig, "cap12", "fig01_correlogramas")

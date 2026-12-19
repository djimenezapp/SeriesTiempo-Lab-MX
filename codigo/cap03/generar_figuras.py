import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, TEXTO2, guardar, nota

rng = np.random.default_rng(123)
n, paths, phi = 100, 8, .7
eps = rng.normal(0, 1, (paths, n))
rw = np.cumsum(eps, axis=1)
ar = np.zeros_like(eps); ar[:, 0] = eps[:, 0] / np.sqrt(1 - phi**2)
for t in range(1, n):
    ar[:, t] = phi * ar[:, t - 1] + eps[:, t]
fig, ax = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True)
for k in range(paths):
    ax[0].plot(rw[k], color=NARANJA, lw=0.9, alpha=0.75)
    ax[1].plot(ar[k], color=AZUL, lw=0.9, alpha=0.75)
lim = 2 * np.sqrt(np.arange(1, n + 1))
ax[0].plot(lim, color=TEXTO2, ls="--", lw=1); ax[0].plot(-lim, color=TEXTO2, ls="--", lw=1)
ax[0].text(n - 1, lim[-1], r"$\pm 2\sqrt{t}$", ha="right", va="bottom", fontsize=8, color=TEXTO2)
band = 2 / np.sqrt(1 - phi**2)
ax[1].axhspan(-band, band, color="#e6e6e6", zorder=0)
ax[1].text(n - 1, band, r"$\pm 2\,\sigma/\sqrt{1-\phi^2}$", ha="right", va="bottom", fontsize=8, color=TEXTO2)
ax[0].set_title("(a) Caminata aleatoria: la dispersión crece con t")
ax[1].set_title(r"(b) AR(1) estacionario, $\phi = 0.7$: regresa hacia su media")
ax[1].set_xlabel("periodo")
for a in ax: a.set_ylabel("nivel")
nota(fig, "Ocho trayectorias simuladas de cada proceso")
fig.tight_layout()
guardar(fig, "cap03", "fig01_memoria")

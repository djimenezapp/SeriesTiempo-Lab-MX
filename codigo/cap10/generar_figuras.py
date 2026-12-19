import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, TEXTO2, guardar, nota

rng = np.random.default_rng(10); e = rng.normal(size=1801); rw = np.cumsum(e[1:])
err = rng.normal(size=(8000, 30)).cumsum(axis=1); h = np.arange(1, 31)
fig, ax = plt.subplots(2, 1, figsize=(7.0, 4.6))
ax[0].plot(e[1:301], color=AZUL, lw=0.7, label="innovaciones")
ax[0].plot(rw[:300], color=NARANJA, lw=1.4, label="caminata")
ax[0].set_xlabel("periodo"); ax[0].set_ylabel("nivel"); ax[0].legend(loc="lower left", fontsize=8)
ax[0].set_title("(a) Una caminata y sus innovaciones (primeros 300 periodos)")
ax[1].plot(h, err.var(axis=0), "o", color=AZUL, ms=4, label="Monte Carlo (8000 trayectorias)")
ax[1].plot(h, h, color=TEXTO2, ls="--", label=r"teoría: $h\sigma^2$")
ax[1].set_xlabel("horizonte h"); ax[1].set_ylabel("varianza del error"); ax[1].legend(loc="upper left", fontsize=8)
ax[1].set_title("(b) La varianza del error crece linealmente con el horizonte")
nota(fig, "Simulación"); fig.tight_layout(); guardar(fig, "cap10", "fig01_caminata")

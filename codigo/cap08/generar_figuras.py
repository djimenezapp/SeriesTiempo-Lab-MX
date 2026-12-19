import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO, TEXTO2, guardar, nota

rng = np.random.default_rng(8); t = np.arange(72)
y = 30 + .5 * t + 6 * np.sin(2 * np.pi * t / 12) + 3 * np.cos(2 * np.pi * t / 12) + rng.normal(0, 1, 72)
X = np.column_stack([np.ones(72), t, np.sin(2 * np.pi * t / 12), np.cos(2 * np.pi * t / 12)])
b = np.linalg.lstsq(X[:60], y[:60], rcond=None)[0]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.plot(t[:60], y[:60], color=AZUL, label="Entrenamiento")
ax.plot(t[60:], y[60:], color=TEXTO, lw=1.6, label="Prueba observada")
ax.plot(t[60:], X[60:] @ b, color=NARANJA, ls="--", lw=1.6, label="Regresión armónica")
ax.plot(t[60:], y[48:60], color=AQUA, ls="-.", lw=1.6, label="Ingenuo estacional")
ax.axvline(59.5, color=TEXTO2, lw=0.8, ls=":")
ax.set_xlabel("mes"); ax.set_ylabel("nivel"); ax.legend(loc="upper left", ncol=2, fontsize=8)
nota(fig, "Serie simulada"); fig.tight_layout(); guardar(fig, "cap08", "fig01_armonica")

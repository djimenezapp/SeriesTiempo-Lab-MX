import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, TEXTO2, guardar

y = np.array([10, 12, 15, 18, 20, 22, 25, 28.]); t = np.arange(1, 9)
b1, b0 = np.polyfit(t, y, 1)
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.vlines(t, b0 + b1 * t, y, color=NARANJA, lw=1.4, label="residuos")
ax.plot(t, b0 + b1 * t, color=TEXTO2, lw=1.2, ls="--", label=r"recta ajustada $\hat y_t = 7.29 + 2.55\,t$")
ax.plot(t, y, "o", color=AZUL, ms=6, label="observaciones")
ax.set_xticks(t); ax.set_xlabel("periodo t"); ax.set_ylabel("nivel")
ax.legend(loc="upper left")
guardar(fig, "cap02", "fig01_recta")

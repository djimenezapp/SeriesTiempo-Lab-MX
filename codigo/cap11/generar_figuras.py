import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, guardar, nota
from cap11_ejemplos import ar1
rng = np.random.default_rng(111)
x_ar, x_rw = ar1(120, .6, rng), rng.normal(size=120).cumsum()
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].plot(x_ar, color=AZUL); ax[0].set_title(r"(a) AR(1), $\phi = 0.6$")
ax[1].plot(x_rw, color=NARANJA); ax[1].set_title("(b) Caminata aleatoria")
for a in ax: a.set_xlabel("periodo"); a.set_ylabel("nivel")
nota(fig, "Trayectorias simuladas (n = 120)"); fig.tight_layout(); guardar(fig, "cap11", "fig01_trayectorias")

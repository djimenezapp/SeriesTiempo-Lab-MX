import sys, matplotlib.pyplot as plt, matplotlib.dates as mdates
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, guardar, nota, serie_laboratorio

s = serie_laboratorio()
fig, ax = plt.subplots(2, 1, figsize=(7.0, 4.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(s.index, s, color=AZUL, lw=1.1, label="serie")
ax[0].plot(s.index, s.rolling(12).mean(), color=NARANJA, lw=2, label="media móvil de 12 meses")
ax[0].set_ylabel("nivel"); ax[0].legend(loc="upper left")
ax[0].set_title("(a) Nivel y media móvil retrospectiva")
ax[1].plot(s.index, s.rolling(12).std(), color=NARANJA, lw=1.6)
ax[1].set_ylabel("desv. estándar"); ax[1].set_title("(b) Desviación estándar móvil de 12 meses")
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
nota(fig, "Serie simulada; las ventanas incompletas no se dibujan")
fig.tight_layout()
guardar(fig, "cap04", "fig01_movil")

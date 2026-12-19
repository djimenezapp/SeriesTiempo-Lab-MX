"""Figuras de los capítulos 13–18 (protocolo común de la Parte III)."""
import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO, TEXTO2, guardar, nota
from metodos_clasicos import comparacion, cobertura_ses, mecanismos_hw

y, pron, elegidos, tabla = comparacion()
t = np.arange(72); tf = t[60:]
VIOLETA, VERDE = "#6a4ce2", "#008a17"


def base(series, cap, nombre, titulo_leyenda=2):
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.plot(t[36:61], y[36:61], color=AZUL, label="Historia")
    ax.plot(tf, y[60:], color=TEXTO, lw=1.8, label="Prueba")
    estilos = ["--", "-.", ":", (0, (5, 1))]
    for (lab, p, c), ls in zip(series, estilos):
        ax.plot(tf, p, color=c, ls=ls, lw=1.6, label=lab)
    ax.axvline(59.5, color=TEXTO2, lw=0.8, ls=":")
    ax.set_xlabel("mes"); ax.set_ylabel("demanda simulada")
    ax.legend(loc="upper left", ncol=titulo_leyenda, fontsize=8)
    nota(fig, "Serie simulada; pronósticos desde el origen del mes 60")
    fig.tight_layout(); guardar(fig, cap, nombre)


base([("Media", pron["Media"], TEXTO2), ("Ingenuo", pron["Ingenuo"], NARANJA),
      ("Estacional", pron["Estacional"], AQUA), ("Deriva", pron["Deriva"], VIOLETA)],
     "cap13", "fig01_referencias", 3)
base([("Recta", pron["Recta"], NARANJA), ("Armónica", pron["Armónica"], AQUA)], "cap14", "fig01_regresion")
base([(f"SMA (w = {elegidos['SMA w']})", pron["SMA"], NARANJA),
      (f"EMA (α = {elegidos['EMA alfa']})", pron["EMA"], AQUA)], "cap15", "fig01_sma_ema")
base([(f"SES (α = {elegidos['SES alfa']})", pron["SES"], NARANJA),
      ("EMA (α = 0.2)", pron["EMA"], AQUA)], "cap16", "fig01_ses")
base([("Holt lineal", pron["Holt lineal"], NARANJA), ("Holt (rejilla completa)", pron["Holt"], VIOLETA)],
     "cap17", "fig01_holt")
base([("Estacional", pron["Estacional"], TEXTO2), ("HW aditivo", pron["HW aditivo"], NARANJA),
      ("HW multiplicativo", pron["HW multiplicativo"], AQUA)], "cap18", "fig01_holt_winters", 3)
# cobertura SES (cap. 16)
por_h, media, conjunta = cobertura_ses()
fig, ax = plt.subplots(figsize=(7.0, 2.6))
hs = np.arange(1, 13)
ax.plot(hs, 100 * por_h, "o-", color=AZUL, label="Cobertura marginal simulada")
ax.axhline(95, color=NARANJA, ls="--", lw=1.2, label="Nominal 95 %")
ax.set_xticks(hs); ax.set_ylim(90, 98); ax.set_xlabel("horizonte"); ax.set_ylabel("cobertura (%)")
ax.legend(fontsize=8, loc="lower left")
nota(fig, "1000 trayectorias, α = 0.4, σ = 2, parámetros conocidos")
fig.tight_layout(); guardar(fig, "cap16", "fig02_cobertura")

# mecanismos HW (cap. 18)
origenes, res = mecanismos_hw()
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for ax, gen in zip(axs, ("aditivo", "multiplicativo")):
    for tipo, c, mk in (("aditivo", NARANJA, "o"), ("multiplicativo", AQUA, "s")):
        ax.plot(origenes, res[(gen, tipo)]["por_origen"], marker=mk, color=c, label=f"HW {tipo}")
    ax.set_title(f"Generador {gen}"); ax.set_xlabel("origen (mes)")
axs[0].set_ylabel("MAE (12 pasos)"); axs[0].legend(fontsize=8)
nota(fig, "Parámetros elegidos con meses 1–60 y congelados; ventanas solapadas")
fig.tight_layout(); guardar(fig, "cap18", "fig02_mecanismos")
print("ok")

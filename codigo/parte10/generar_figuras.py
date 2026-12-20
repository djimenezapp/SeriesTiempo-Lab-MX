"""Figuras de los capítulos 63–67 (Parte X)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO2, guardar, nota   # noqa: E402
import proyectos as P                                                     # noqa: E402

CLARO = "#9cc4f0"

# cap. 63 ------------------------------------------------------------
a = P.laboratorio63()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.6, 1]))
t = a["ids"][a["te"]]; m = t >= 500
ax1.plot(t[m], a["y"][t[m], 1] / 1000, color=CLARO, lw=1.6, label="observado")
ax1.plot(t[m], a["pred"][m, 1] / 1000, color=AZUL, lw=1.1, label="Ridge global")
ax1.set_xlabel("día"); ax1.set_ylabel("accesos de B (miles)"); ax1.set_ylim(12, 52)
ax1.legend(fontsize=7.5, loc="upper left", ncol=2)
x = np.arange(3)
ax2.bar(x - 0.2, a["mae_unidad"], 0.38, color=AZUL, label="Ridge")
ax2.bar(x + 0.2, a["mae_ing"], 0.38, color=NARANJA, label="ingenuo 7")
ax2.set_xticks(x, P.UNIDADES63); ax2.set_ylabel("MAE (accesos)"); ax2.legend(fontsize=7.5)
nota(fig, "Tres unidades ficticias; no son cifras del STC; semilla 63")
fig.tight_layout(); guardar(fig, "cap63", "fig01_afluencia")

# cap. 64 ------------------------------------------------------------
b = P.laboratorio64()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
Z = b["Constante"]["Z"]; d = np.arange(len(Z))
for i, (nom, c) in enumerate(zip("SEIRD", (AZUL, AQUA, NARANJA, TEXTO2, "#191919"))):
    ax1.plot(d, Z[:, i] / 1000, color=c, lw=1.2, label=nom)
ax1.set_xlabel("día"); ax1.set_ylabel("personas esperadas (miles)"); ax1.legend(fontsize=7.5, ncol=3, loc="center right", bbox_to_anchor=(1, 0.6))
ax2.plot(d, b["Constante"]["Z"][:, 2], color=AZUL, lw=1.3, label="beta 0.30 constante")
ax2.plot(d, b["Cambio de beta"]["Z"][:, 2], color=NARANJA, lw=1.3, label="beta 0.12 desde el día 45")
ax2.set_xlabel("día"); ax2.set_ylabel("I esperados"); ax2.legend(fontsize=7.5)
nota(fig, "Parámetros ilustrativos, no calibrados; N = 100 000")
fig.tight_layout(); guardar(fig, "cap64", "fig01_seird")

# cap. 65 ------------------------------------------------------------
c = P.laboratorio65()
nc = P.nowcast65(c["sim"])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.6, 1]))
t = c["ids"][c["te"]]
ax1.plot(t, c["sim"]["rep"][t], color=CLARO, lw=1.6, label="notificado")
ax1.plot(t, c["pred"], color=AZUL, lw=1.1, label="Poisson")
ax1.set_xlabel("día de notificación"); ax1.set_ylabel("conteo"); ax1.legend(fontsize=7.5)
ax2.bar(nc.antiguedad - 0.27, nc.final, 0.26, color=TEXTO2, label="final (sólo evaluación)")
ax2.bar(nc.antiguedad, nc.parcial, 0.26, color=CLARO, label="disponible al corte")
ax2.bar(nc.antiguedad + 0.27, nc.nowcast, 0.26, color=AZUL, label="nowcast")
ax2.set_xlabel("antigüedad de la cohorte (días)"); ax2.set_ylabel("casos"); ax2.legend(fontsize=6.5, loc="upper right")
ax2.set_ylim(0, 36)
nota(fig, "Conteos sintéticos; corte 500; semilla 65")
fig.tight_layout(); guardar(fig, "cap65", "fig01_nowcast")

# cap. 66 ------------------------------------------------------------
e = P.laboratorio66()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.6, 1]))
ids = e["espacial"]["ids"]; m = ids >= 1580
ax1.plot(ids[m], e["y"][ids[m], 0], color=CLARO, lw=1.6, label="observado")
ax1.plot(ids[m], e["espacial"]["P"][m, 0], color=AZUL, lw=1.1, label="espacial")
ax1.set_xlabel("hora"); ax1.set_ylabel("PM2.5 simulado, estación A"); ax1.legend(fontsize=7.5, ncol=2, loc="upper left")
x = np.arange(4)
ax2.bar(x - 0.2, e["local"]["estacion"], 0.38, color=NARANJA, label="local")
ax2.bar(x + 0.2, e["espacial"]["estacion"], 0.38, color=AZUL, label="espacial")
ax2.set_xticks(x, list("ABCD")); ax2.set_ylabel("MAE de prueba"); ax2.set_ylim(0, 1.6)
ax2.legend(fontsize=7.5, loc="upper center", ncol=2)
nota(fig, "Cuatro estaciones ficticias; no son datos de la RAMA; semilla 66")
fig.tight_layout(); guardar(fig, "cap66", "fig01_contaminacion")

# cap. 67 ------------------------------------------------------------
f = P.laboratorio67()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 3.9), sharex=True)
d = np.arange(1400, 1800)
ax1.plot(d, f["r"][1400:], color=AZUL, lw=0.8)
ax1.set_ylabel("rendimiento (%)")
ax2.plot(d, f["h"][1400:], color=CLARO, lw=1.6, label="varianza simulada")
ax2.plot(d, f["f"][1400:], color=AZUL, lw=1.1, label=f"EWMA (lambda {f['lam']:.2f})")
ax2.plot(d, f["const"][1400:], color=NARANJA, lw=1.1, ls="--", label="constante")
ax2.set_xlabel("día"); ax2.set_ylabel("varianza (%²)"); ax2.legend(fontsize=7.5, ncol=3, loc="upper right")
nota(fig, "GARCH(1,1) sintético; la varianza verdadera sólo se conoce por ser simulación; semilla 67")
fig.tight_layout(); guardar(fig, "cap67", "fig01_volatilidad")
print("figuras de la Parte X listas")

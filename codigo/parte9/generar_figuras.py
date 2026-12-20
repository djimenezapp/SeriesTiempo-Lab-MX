"""Figuras de los capítulos 58–62 (Parte IX)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO2, guardar, nota   # noqa: E402
import temas_avanzados as TA                                              # noqa: E402

CLARO = "#9cc4f0"

# cap. 58 ------------------------------------------------------------
a = TA.laboratorio58()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.5, 1]))
t = np.arange(480, 601)
ax1.plot(t, a["y"][480:601], color=CLARO, lw=1.6, label="referencia retenida")
ax1.plot(t, a["ejemplo"][:121], color=AZUL, lw=1.1, label="sintética por bloques")
ax1.set_xlabel("tiempo"); ax1.set_ylabel("valor"); ax1.set_ylim(3.5, 17.5)
ax1.legend(fontsize=7.5, loc="upper left", ncol=2)
k = np.arange(25)
ax2.plot(k, [TA.acf(a["ref"], j) if j else 1 for j in k], color=TEXTO2, lw=1.4, label="referencia")
for nombre, seqs, c in (("IID", a["iid_s"], NARANJA), ("bloques", a["sint"], AZUL)):
    ax2.plot(k, np.median([[TA.acf(x, j) if j else 1 for j in k] for x in seqs], 0), color=c, lw=1.2, label=nombre)
ax2.set_xlabel("rezago"); ax2.set_ylabel("ACF residual"); ax2.legend(fontsize=7.5)
nota(fig, "Medianas de 200 trayectorias por método; semilla 58")
fig.tight_layout(); guardar(fig, "cap58", "fig01_sinteticas")

# cap. 59 ------------------------------------------------------------
b = TA.laboratorio59()
fig, axs = plt.subplots(2, 1, figsize=(7.2, 3.9), sharex=True)
sl = slice(720, 816)
for ax, (nombre, r) in zip(axs, b["res"].items()):
    ax.fill_between(b["t"][sl], r["lo"][sl], r["hi"][sl], color=CLARO, alpha=0.55, lw=0, label="intervalo 90 %")
    ax.plot(b["t"][sl], b["p"][sl], color=AZUL, lw=1.1, label="media")
    fuera = (b["y"][sl] < r["lo"][sl]) | (b["y"][sl] > r["hi"][sl])
    ax.scatter(b["t"][sl][~fuera], b["y"][sl][~fuera], s=7, color=TEXTO2, zorder=3, label="observado")
    ax.scatter(b["t"][sl][fuera], b["y"][sl][fuera], s=14, color=NARANJA, zorder=4, label="fuera")
    ax.set_title(f"Radio {nombre.lower()}  (cobertura de prueba {r['cobertura']:.3f})", fontsize=9)
    ax.set_ylabel("valor")
axs[0].legend(fontsize=7.5, ncol=4, loc="upper right")
axs[1].set_xlabel("tiempo")
nota(fig, "Primeras 96 horas de prueba; calibración 480–719; semilla 59")
fig.tight_layout(); guardar(fig, "cap59", "fig01_intervalos")

# cap. 60 ------------------------------------------------------------
c = TA.laboratorio60()
idx = 235
campos = [("Observado", c["Y"][idx]), ("AR local", c["modelos"]["AR local"]["P"][idx - 1]),
          ("STAR", c["modelos"]["STAR"]["P"][idx - 1])]
lim = max(np.abs(v).max() for _, v in campos)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, (nombre, v) in zip(axs, campos):
    im = ax.imshow(v.reshape(5, 5), cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_title(nombre, fontsize=9); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.colorbar(im, ax=axs, shrink=0.8, label="valor")
nota(fig, f"Fecha retenida {idx}; escala común; semilla 60")
guardar(fig, "cap60", "fig01_rejilla")

# cap. 61 ------------------------------------------------------------
d = TA.laboratorio61()
agg = d["agg"]["mean"].unstack(1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.3, 1]))
ax1.plot(agg.columns, agg.loc[0], color=AZUL, lw=1.0)
ax1.set_xlabel("hora de evento"); ax1.set_ylabel("media del sensor 0")
im = ax2.imshow(agg.iloc[:, :72].to_numpy(), aspect="auto", cmap="Blues")
ax2.set_xlabel("primeras 72 h"); ax2.set_ylabel("sensor"); ax2.grid(False)
fig.colorbar(im, ax=ax2, label="media")
nota(fig, "360 000 eventos leídos en bloques de 23 000; semilla 61")
fig.tight_layout(); guardar(fig, "cap61", "fig01_agregacion")

# cap. 62 ------------------------------------------------------------
e = TA.laboratorio62()
err = np.abs(e["y"][e["t"]] - e["pred"])
movil = np.convolve(err, np.ones(14) / 14, mode="valid")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 3.8))
m = e["t"] >= 540
ax1.plot(e["t"][m], e["y"][e["t"]][m], color=CLARO, lw=1.6, label="observado")
ax1.plot(e["t"][m], e["pred"][m], color=AZUL, lw=1.1, label="artefacto recargado")
ax1.set_xlabel("día"); ax1.set_ylabel("valor"); ax1.set_ylim(35.5, 50.5)
ax1.legend(fontsize=7.5, ncol=2, loc="upper left")
ax2.plot(e["t"][13:], movil, color=AQUA, lw=1.3)
ax2.axhline(e["ingenuo"], color=NARANJA, lw=1, ls="--", label=f"ingenuo estacional {e['ingenuo']:.2f}")
ax2.set_xlabel("día"); ax2.set_ylabel("MAE móvil (14 días)"); ax2.legend(fontsize=7.5)
nota(fig, "Pronósticos a un paso desde datos/cap62_modelo.json; semilla 62")
fig.tight_layout(); guardar(fig, "cap62", "fig01_despliegue")
print("figuras de la Parte IX listas")

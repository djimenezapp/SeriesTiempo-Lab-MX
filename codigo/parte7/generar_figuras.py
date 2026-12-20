"""Figuras de los capítulos 44–50 (Parte VII)."""
import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO, TEXTO2, guardar, nota
import aprendizaje_automatico as A

VIOLETA = "#6a4ce2"
CLARO = "#9cc4f0"


def barras_val(val, elegido, cap, nombre, titulo):
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    nombres = list(val); v = [val[k] for k in nombres]
    colores = [NARANJA if k == elegido else CLARO for k in nombres]
    b = ax.barh(nombres, v, color=colores, height=0.55)
    for bi, vi in zip(b, v):
        ax.text(vi + 0.02, bi.get_y() + bi.get_height() / 2, f"{vi:.3f}", va="center", color=TEXTO, fontsize=8)
    ax.set_xlabel("MAE de validación"); ax.set_xlim(0, max(v) * 1.18); ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    nota(fig, titulo)
    fig.tight_layout(); guardar(fig, cap, nombre)


# ---------------------------------------------------------------- cap. 44
r = A.cap44(); ix, te, Y = r["ix"], r["te"], r["Y"]
sel = ix[te] < 700
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.plot(ix[te][sel], Y[te][sel], color=TEXTO, lw=1.6, label="Real")
ax.plot(ix[te][sel], r["filas"]["Ridge completo"][3][sel], color=NARANJA, lw=1.5, ls="--", label="Ridge con calendario y rezagos")
ax.plot(ix[te][sel], r["ingenuo"][te][sel], color=VIOLETA, lw=1.2, ls=":", label="Ingenuo semanal")
ax.set_xlabel("día de prueba"); ax.set_ylabel("demanda"); ax.legend(fontsize=8, ncol=3, loc="upper left")
ax.set_ylim(top=ax.get_ylim()[1] + 3)
nota(fig, "Primeros 50 días de prueba; pronóstico a un paso")
fig.tight_layout(); guardar(fig, "cap44", "fig01_ridge")

# ---------------------------------------------------------------- caps. 45–47
r = A.cap45(); barras_val(r["val"], r["mejor"], "cap45", "fig01_svr", "Ridge y SVR RBF; misma partición cronológica")
r = A.cap46()
imp = sorted(r["importancias"].items(), key=lambda z: z[1])
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.barh([k for k, _ in imp], [v for _, v in imp], color=AZUL, height=0.6)
ax.set_xlabel("importancia por reducción de impureza"); ax.grid(axis="y", visible=False)
nota(fig, "Bosque elegido (profundidad 6); no es evidencia causal")
fig.tight_layout(); guardar(fig, "cap46", "fig01_importancias")
r = A.cap47(); barras_val(r["val"], r["mejor"], "cap47", "fig01_boosting", "Boosting de scikit-learn, XGBoost y LightGBM")

# ---------------------------------------------------------------- cap. 48
r = A.cap48(); t, y = r["t"], r["y"]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.plot(t[450:], y[450:], color=CLARO, lw=1, label="Observado")
ax.plot(t[450:], r["pred"][450:], color=NARANJA, lw=1.6, label="Modelo aditivo")
ax.axvline(519.5, color=TEXTO2, ls=":", lw=1, label="Origen fijo")
ax.set_xlabel("día"); ax.set_ylabel("demanda"); ax.legend(fontsize=8, ncol=3, loc="upper left")
ax.set_ylim(top=ax.get_ylim()[1] + 2)
nota(fig, "Los 120 días a la derecha del origen se predicen sin actualizar")
fig.tight_layout(); guardar(fig, "cap48", "fig01_aditivo")

# ---------------------------------------------------------------- cap. 49
r = A.cap49(); X, g = r["X"], r["g"]; et = r["dtw"][2]; med = r["dtw"][1]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for k, ax in enumerate(axs):
    for i in np.where(et == k)[0]:
        ax.plot(X[i], color=[AZUL, NARANJA][k], lw=0.8, alpha=0.45)
    ax.plot(X[med[k]], color=TEXTO, lw=1.8, label="medoide")
    ax.set_title(f"Grupo DTW {k + 1} ({np.sum(et == k)} curvas)"); ax.set_xlabel("índice")
axs[0].legend(fontsize=8)
nota(fig, "16 curvas de dos familias con desplazamientos aleatorios")
fig.tight_layout(); guardar(fig, "cap49", "fig01_dtw")

# ---------------------------------------------------------------- cap. 50
r = A.cap50(); idx, s, test = r["idx"], r["s"], r["test"]
fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.0), sharex=True)
tt = idx[test]
axs[0].plot(tt, r["y"][tt], color=CLARO, lw=1)
axs[0].plot(tt[r["verdad"][tt]], r["y"][tt][r["verdad"][tt]], "o", color=TEXTO, ms=4, label="anomalía real")
axs[0].set_ylabel("señal"); axs[0].legend(fontsize=8, loc="upper left")
axs[1].plot(tt, s[test], color=AZUL, lw=1)
axs[1].axhline(r["umbral_if"], color=TEXTO2, ls="--", lw=1)
al = r["a_if"][test]
axs[1].plot(tt[al], s[test][al], "o", color=NARANJA, ms=4, label="alarma")
axs[1].set_ylabel("puntuación IF"); axs[1].set_xlabel("índice"); axs[1].legend(fontsize=8, loc="upper left")
nota(fig, "Umbral: cuantil 0.98 de validación (300–349)")
fig.tight_layout(); guardar(fig, "cap50", "fig01_anomalias")
print("ok")

# ------------------------------------------------ v0.21: figuras nuevas 46, 48 y 50
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "soluciones"))
import soluciones_parte7 as SP

c = SP.cambio46()
fig, ax = plt.subplots(figsize=(7.0, 2.7))
pos = np.arange(2)
for k, (nom, col) in enumerate((("bosque", AZUL), ("ridge", NARANJA))):
    v = [c["sin ruptura"][nom], c["con ruptura"][nom]]
    ax.bar(pos + (k - 0.5) * 0.36, v, 0.34, color=col, label="bosque" if nom == "bosque" else "Ridge")
    for x, h in zip(pos + (k - 0.5) * 0.36, v):
        ax.text(x, h + 0.2, f"{h:.2f}", ha="center", fontsize=8, color=TEXTO)
ax.set_xticks(pos); ax.set_xticklabels(["sin ruptura", "incremento +8"]); ax.set_ylabel("MAE (un paso)")
ax.legend(fontsize=8, loc="upper left")
nota(fig, "Parámetros congelados con datos hasta el índice 649")
fig.tight_layout(); guardar(fig, "cap46", "fig02_cambio")

r = SP.ruptura48()
t = r["t"]
fig, ax = plt.subplots(figsize=(7.0, 2.9))
ax.plot(t[460:], r["y2"][460:], color=CLARO, lw=1.0, label="observado con ruptura")
ax.plot(t[520:], r["p1"][520:], color=AZUL, lw=1.4, label="origen 519")
ax.plot(t[580:], r["p2"][580:], color=NARANJA, lw=1.4, label="origen 579")
ax.axvline(550, color=TEXTO2, ls=":", lw=0.9); ax.text(551, ax.get_ylim()[1] * 0.98, "ruptura no anunciada",
                                                        fontsize=7.5, color=TEXTO2, va="top")
ax.set_xlabel("día"); ax.set_ylabel("demanda"); ax.legend(fontsize=8, loc="lower left", ncol=3)
nota(fig, "Salto de 8 desde el día 550 y evento de 10 en el 570; semilla 48")
fig.tight_layout(); guardar(fig, "cap48", "fig02_ruptura")

d = SP.detectores50()
idx, rr, test = d["idx"], d["r"], d["test"]
u = d["res"]["absoluto"]["umbral"]
fig, ax = plt.subplots(figsize=(7.0, 2.9))
ax.plot(idx[test], np.abs(rr[test]), color=AZUL, lw=0.9, label="residuo absoluto")
ax.axhline(u, color=TEXTO2, ls="--", lw=0.9, label="umbral previo")
v = d["verdad"][idx]
ax.plot(idx[test & v], np.abs(rr[test & v]), "o", color=AQUA, ms=4, label="anomalías reales")
al = d["res"]["absoluto"]["alarmas"]
fa = [a for a in al if not d["verdad"][a]]
ax.plot(fa, np.abs(rr[np.isin(idx, fa)]), "x", color=NARANJA, ms=6, label="falsas alarmas")
ax.set_xlabel("índice temporal"); ax.set_ylabel("puntuación"); ax.legend(fontsize=8, ncol=2, loc="upper left")
nota(fig, "Residuo estacional de rezago 24; umbral: cuantil 0.98 de validación")
fig.tight_layout(); guardar(fig, "cap50", "fig02_ecos")
print("ok v0.21")

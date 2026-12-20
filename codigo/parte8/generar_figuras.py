"""Figuras de los capítulos 51–54 (Parte VIII)."""
import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO, TEXTO2, guardar, nota
import redes_numpy as R

CLARO = "#9cc4f0"
NOMBRE = {"mlp": "MLP", "rnn": "RNN", "lstm": "LSTM", "gru": "GRU"}
res = {}
for cap, tipo in ((51, "mlp"), (52, "rnn"), (53, "lstm"), (54, "gru")):
    r = R.laboratorio(tipo); res[tipo] = r
    t = r["d"]["idx"][r["d"]["te"]]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.plot(t, r["obs"], color=CLARO, lw=1.6, label="observado")
    ax.plot(t, r["pred"], color=AZUL, lw=1.2, label=f"{NOMBRE[tipo]} (MAE {r['mae']:.3f})")
    ax.set_xlabel("índice"); ax.set_ylabel("valor"); ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.set_ylim(-2.4, 2.6)
    nota(fig, "Prueba 600–719, un paso con ventanas actualizadas; semilla 54")
    fig.tight_layout(); guardar(fig, f"cap{cap}", "fig01_laboratorio")
    print(cap, tipo, round(r["mae"], 4))

# cap. 51: curva de validación
fig, ax = plt.subplots(figsize=(7.0, 2.6))
for tipo, c in (("mlp", AZUL), ("rnn", NARANJA), ("lstm", AQUA), ("gru", TEXTO2)):
    ax.plot(np.arange(1, 101), res[tipo]["historia"], color=c, lw=1.2, label=NOMBRE[tipo])
ax.set_yscale("log"); ax.set_xlabel("época"); ax.set_ylabel("MSE de validación (escala estándar)")
ax.legend(fontsize=8, ncol=4, loc="upper right")
nota(fig, "Se conservan los pesos de la época con menor MSE de validación")
fig.tight_layout(); guardar(fig, "cap51", "fig02_validacion")

# cap. 52: productos de Jacobianos escalares
k = np.arange(0, 49)
fig, ax = plt.subplots(figsize=(7.0, 2.6))
for a, c in ((0.5, AZUL), (0.9, AQUA), (1.1, NARANJA)):
    ax.semilogy(k, a ** k, color=c, lw=1.5, label=f"a = {a}")
ax.set_xlabel("retardo k"); ax.set_ylabel("$a^k$"); ax.legend(fontsize=8)
nota(fig, "Jacobianos escalares constantes; no son mediciones de una red entrenada")
fig.tight_layout(); guardar(fig, "cap52", "fig02_jacobianos")

# cap. 53: atenuación por la compuerta de olvido
fig, ax = plt.subplots(figsize=(7.0, 2.6))
for f, c in ((0.8, NARANJA), (0.95, AZUL), (0.99, AQUA)):
    ax.plot(k, f ** k, color=c, lw=1.5, label=f"f = {f}  (semivida {np.log(.5) / np.log(f):.1f})")
ax.axhline(0.5, color=TEXTO2, lw=0.8, ls=":")
ax.set_xlabel("pasos k"); ax.set_ylabel("ruta directa $f^k$"); ax.legend(fontsize=8)
fig.tight_layout(); guardar(fig, "cap53", "fig02_olvido")

# cap. 54: origen fijo frente a un paso actualizado
d = R.preparar(R.serie(), 24)
p, _ = R.entrenar("gru", d, H=8, epocas=65, semilla=54)
rec = R.recursivo("gru", p, d, 599, 24)
upd = R.evaluar("gru", p, d)[1][:24]
h = np.arange(1, 25)
fig, ax = plt.subplots(figsize=(7.0, 2.8))
ax.plot(h, d["y"][600:624], color=CLARO, lw=1.6, marker="o", ms=3, label="observado")
ax.plot(h, rec, color=NARANJA, lw=1.3, label="origen fijo, recursivo")
ax.plot(h, upd, color=AZUL, lw=1.3, ls="--", label="un paso actualizado")
ax.set_xlabel("horizonte desde el origen 599"); ax.set_ylabel("valor"); ax.legend(fontsize=8, ncol=3, loc="lower left")
ax.set_ylim(-2.6, 2.4)
nota(fig, "GRU de 8 estados, semilla 54; dos protocolos con información distinta")
fig.tight_layout(); guardar(fig, "cap54", "fig02_protocolos")
print("ok")

# ------------------------------------------------ caps. 55–57
import modelos_avanzados as MA
r = MA.cnn_laboratorio(); d = r["d"]; t = d["idx"][d["te"]]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1, 1.6]))
axs[0].plot(np.arange(1, 181), r["historia"], color=AZUL, lw=1.1); axs[0].axvline(r["epoca"], color=TEXTO2, ls=":", lw=0.9)
axs[0].set_xlabel("actualización"); axs[0].set_ylabel("MAE de validación"); axs[0].set_ylim(0.1, 0.8)
axs[1].plot(t[-72:], d["y"][t[-72:]], color=CLARO, lw=1.6, label="observado")
axs[1].plot(t[-72:], r["pred"][-72:], color=AZUL, lw=1.2, label="CNN causal")
axs[1].set_xlabel("índice"); axs[1].legend(fontsize=8, loc="upper right", ncol=2); axs[1].set_ylim(-2.4, 2.6)
nota(fig, "Kernel 3, dilataciones 1 y 4, 12 canales; selección por MAE de validación")
fig.tight_layout(); guardar(fig, "cap55", "fig01_laboratorio")

a = MA.att_laboratorio(); d = a["d"]; t = d["idx"][d["te"]]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
axs[0].plot(t[-72:], d["y"][t[-72:]], color=CLARO, lw=1.6, label="observado")
axs[0].plot(t[-72:], a["pred"][-72:], color=AZUL, lw=1.2, label="atención")
axs[0].set_xlabel("índice"); axs[0].legend(fontsize=8, loc="upper right", ncol=2); axs[0].set_ylim(-2.4, 2.6)
im = axs[1].imshow(a["A"][-24:, ::-1], aspect="auto", cmap="Blues", extent=[0.5, 24.5, 24.5, 0.5])
axs[1].set_xlabel("rezago (1 = reciente)"); axs[1].set_ylabel("últimas 24 emisiones")
fig.colorbar(im, ax=axs[1], fraction=0.05, pad=0.03)
nota(fig, "Una consulta desde el último token; filas: emisiones, columnas: rezagos")
fig.tight_layout(); guardar(fig, "cap56", "fig01_atencion")

res, ej = MA.transferencia()
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1.1, 1.4]))
nombres = ["Transferencia", "Adaptado", "Local", "Persistencia"]
axs[0].boxplot([v for v in res.values()], tick_labels=nombres, widths=0.5,
               medianprops=dict(color=NARANJA), boxprops=dict(color=AZUL))
axs[0].tick_params(axis="x", labelsize=7, rotation=20); axs[0].set_ylabel("MAE / escala inicial")
axs[1].plot(ej["t"], ej["y"], color=CLARO, lw=1.6, label="observado")
axs[1].plot(ej["t"], ej["pred"], color=AZUL, lw=1.1, label="adaptado")
axs[1].set_xlim(120, 180); axs[1].set_xlabel("índice"); axs[1].legend(fontsize=8, loc="upper right")
nota(fig, "60 series fuente y 12 tareas objetivo sintéticas; semilla 57")
fig.tight_layout(); guardar(fig, "cap57", "fig01_transferencia")
print("ok 55-57")

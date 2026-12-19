"""Figuras de los capítulos 19–24 (Parte IV)."""
import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO, TEXTO2, guardar, nota
import modelos_arima as M

VIOLETA = "#6a4ce2"


def pronostico(t, y, T, series, cap, nombre, ini, ylab="serie sintética"):
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.plot(t[ini:T + 1], y[ini:T + 1], color=AZUL, label="Historia")
    ax.plot(t[T:], y[T:], color=TEXTO, lw=1.8, label="Prueba")
    for (lab, p, c), ls in zip(series, ["--", "-.", ":"]):
        ax.plot(t[T:], p, color=c, ls=ls, lw=1.6, label=lab)
    ax.axvline(T - 0.5, color=TEXTO2, lw=0.8, ls=":")
    ax.set_xlabel("periodo"); ax.set_ylabel(ylab)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    nota(fig, f"Serie simulada; pronósticos conjuntos desde el origen T = {T}")
    fig.tight_layout(); guardar(fig, cap, nombre)


def stems(ax, r, color, titulo, n):
    k = np.arange(len(r))
    ax.vlines(k, 0, r, color=color, lw=2); ax.plot(k, r, "o", color=color, ms=4)
    b = 1.96 / np.sqrt(n)
    ax.axhspan(-b, b, color="#e6e6e6", zorder=0)
    ax.axhline(0, color=TEXTO2, lw=0.6); ax.set_title(titulo); ax.set_xlabel("rezago")


r = M.cap19(); x = r["x"]
pronostico(np.arange(300), x, 280, [("AR(2)", r["pred"], NARANJA),
           ("Ingenuo", np.repeat(x[279], 20), TEXTO2)], "cap19", "fig01_ar2", 250)

r = M.cap20(); x = r["x"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
stems(axs[0], M.acf(x[:280], 8), AZUL, "MA(1) simulado", 280)
stems(axs[1], M.acf(r["aj"]["e"][24:], 8), NARANJA, "Innovaciones estimadas", 256)
axs[0].set_ylabel("ACF"); nota(fig, "Bandas grises: ±1.96/√n, referencias puntuales")
fig.tight_layout(); guardar(fig, "cap20", "fig01_acf_ma1")

r = M.cap21(); x = r["x"]
pronostico(np.arange(360), x, 340, [("ARMA(1,1)", r["pred"], NARANJA),
           ("Ingenuo", np.repeat(x[339], 20), TEXTO2)], "cap21", "fig01_arma11", 310)

r = M.cap22(); y = r["y"]
deriva = y[279] + (y[279] - y[0]) / 279 * np.arange(1, 21)
pronostico(np.arange(300), y, 280, [("ARIMA(1,1,1)", r["pred"], NARANJA),
           ("Ingenuo", np.repeat(y[279], 20), TEXTO2), ("Deriva", deriva, VIOLETA)],
           "cap22", "fig01_arima", 250)

r = M.cap23(); e = r["e"][24:]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
axs[0].plot(np.arange(24, 300), e, color=AZUL, lw=0.9); axs[0].set_title("Innovaciones de entrenamiento")
axs[0].set_xlabel("periodo")
stems(axs[1], M.acf(e, 15), NARANJA, "ACF residual", len(e))
nota(fig, "AR(1) elegido por MAE de validación")
fig.tight_layout(); guardar(fig, "cap23", "fig01_residuos")

r = M.cap24(); y = r["y"]; p = r["pron"]
pronostico(np.arange(180), y, 156, [("SARIMA", p["SARIMA seleccionado"], NARANJA),
           ("Ingenuo estacional", p["Ingenuo estacional"], AQUA), ("AR(1) en nivel", p["AR(1) en nivel"], VIOLETA)],
           "cap24", "fig01_sarima", 120, "serie mensual sintética")
print("ok")

# ------------------------------------------------ cap. 24, cuatro orígenes (v0.19)
r = M.origenes24()
fig, ax = plt.subplots(figsize=(7.0, 3.0))
mes = np.arange(1, 13)
for (k, c, mk) in (("SARIMA", AZUL, "o"), ("HW", NARANJA, "s"), ("Estacional", AQUA, "^")):
    ax.plot(mes, r["por_mes"][k], marker=mk, ms=4, color=c, label=f"{k} ({r['total'][k]:.3f})")
ax.set_xticks(mes); ax.set_xlabel("mes del ciclo (enero = 1)"); ax.set_ylabel("MAE de cuatro orígenes")
ax.legend(fontsize=8, loc="upper right")
nota(fig, "Simulación SARIMA con AR estacional, semilla 2411; orígenes 156, 168, 180 y 192")
fig.tight_layout(); guardar(fig, "cap24", "fig02_origenes")
print("ok 24 v0.19")

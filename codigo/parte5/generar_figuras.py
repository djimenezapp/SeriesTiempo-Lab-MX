"""Figuras de los capítulos 25–34."""
import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO, TEXTO2, guardar, nota
import modelos_estimacion as M

VIOLETA = "#6a4ce2"

# ---------------------------------------------------------------- cap. 25
r = M.cap25(); y, T = r["y"], r["T"]; t = np.arange(len(y))
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.plot(t[168:T + 1], y[168:T + 1], color=AZUL, label="Historia")
ax.plot(t[T:], y[T:], color=TEXTO, lw=1.8, label="Prueba")
for (lab, c), ls in zip([("Regresión con errores AR(1)", NARANJA), ("MCO sin dinámica", VIOLETA),
                         ("Ingenuo estacional", AQUA)], ["--", "-.", ":"]):
    ax.plot(t[T:], r["pron"][lab], color=c, ls=ls, lw=1.6, label=lab)
ax.axvline(T - 0.5, color=TEXTO2, lw=0.8, ls=":")
ax.set_xlabel("mes"); ax.set_ylabel("serie sintética")
ax.legend(loc="upper left", ncol=3, fontsize=7.5)
ax.set_ylim(top=ax.get_ylim()[1] + 5)
nota(fig, "Serie simulada con calendario conocido; origen T = 216")
fig.tight_layout(); guardar(fig, "cap25", "fig01_armax")

# ---------------------------------------------------------------- cap. 26
r = M.cap26(); Y, T = r["Y"], r["T"]; t = np.arange(len(Y))
fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.0), sharex=True)
for k, ax in enumerate(axs):
    ax.plot(t[360:T + 1], Y[360:T + 1, k], color=AZUL, label="Historia")
    ax.plot(t[T:], Y[T:, k], color=TEXTO, lw=1.8, label="Prueba")
    ax.plot(t[T:], r["px"][:, k], color=NARANJA, ls="--", lw=1.6, label="VARX(1)")
    ax.plot(t[T:], r["pv"][:, k], color=VIOLETA, ls="-.", lw=1.6, label="VAR(1)")
    ax.axvline(T - 0.5, color=TEXTO2, lw=0.8, ls=":")
    ax.set_ylabel(f"variable {k + 1}")
axs[0].legend(loc="upper left", ncol=4, fontsize=7.5)
axs[0].set_ylim(top=axs[0].get_ylim()[1] + 2.5)
axs[1].set_xlabel("periodo")
nota(fig, "Simulación bivariada; calendario futuro conocido")
fig.tight_layout(); guardar(fig, "cap26", "fig01_varx")

# ---------------------------------------------------------------- cap. 27
r = M.cap27(); x, h, H, T = r["r"], r["h"], r["H"], r["T"]; t = np.arange(len(x))
fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.0), sharex=True,
                        gridspec_kw={"height_ratios": [1, 1.1]})
axs[0].plot(t[T:], x[T:], color=AZUL, lw=0.7); axs[0].set_ylabel("innovación $r_t$")
axs[0].set_title("Prueba: innovaciones simuladas")
axs[1].plot(t[T:], h[T:], color=TEXTO, lw=1.6, label="Varianza generadora")
axs[1].plot(t[T:], H[T:], color=NARANJA, ls="--", lw=1.4, label="GARCH(1,1) a un paso")
axs[1].axhline(np.mean(x[:T] ** 2), color=VIOLETA, ls="-.", lw=1.4, label="Constante")
axs[1].set_ylabel("varianza"); axs[1].set_xlabel("periodo")
axs[1].legend(loc="upper left", ncol=3, fontsize=7.5)
nota(fig, "La varianza generadora sólo se conoce en simulación")
fig.tight_layout(); guardar(fig, "cap27", "fig01_garch")

# ---------------------------------------------------------------- cap. 28
r = M.cap28(); xg = r["x"]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.plot(xg, r["y"], "o", color=AZUL, ms=4, alpha=0.75, label="Datos")
ax.plot(xg, 2 + 1.5 * xg, color=TEXTO, lw=1.8, label="Media generadora")
ax.plot(xg, r["b_mco"][0] + r["b_mco"][1] * xg, color=NARANJA, ls="--", lw=1.6, label="MCO")
ax.plot(xg, r["b_mcp"][0] + r["b_mcp"][1] * xg, color=VIOLETA, ls="-.", lw=1.6, label="MCP")
ax.set_xlabel("$x$"); ax.set_ylabel("respuesta"); ax.legend(loc="upper left", ncol=2, fontsize=8)
nota(fig, "Desviación estándar 0.5 + 0.35x, conocida por simulación")
fig.tight_layout(); guardar(fig, "cap28", "fig01_mcp")

# ---------------------------------------------------------------- cap. 29
r = M.cap29(); g, p = r["rejilla"], r["perfil"]
fig, ax = plt.subplots(figsize=(7.0, 2.8))
ax.plot(g, p - p.min(), color=AZUL, lw=1.8)
ax.axvline(r["exacta"][1], color=NARANJA, ls="--", lw=1.4, label="MV exacta")
ax.set_xlabel(r"$\phi$"); ax.set_ylabel("NLL perfilada − mínimo")
ax.legend(loc="upper left", fontsize=8)
nota(fig, "Media y escala reoptimizadas en cada punto")
fig.tight_layout(); guardar(fig, "cap29", "fig01_perfil")

# ---------------------------------------------------------------- cap. 30
r = M.cap30()
fig, ax = plt.subplots(figsize=(5.6, 2.8))
v = [r["tasa_t"], r["tasa_hac"]]
b = ax.bar(["t i.i.d.", "HAC normal"], v, color=[NARANJA, AZUL], width=0.5)
for bi, vi in zip(b, v):
    ax.text(bi.get_x() + bi.get_width() / 2, vi + 1, f"{vi:.1f} %", ha="center", color=TEXTO)
ax.axhline(5, color=TEXTO2, ls="--", lw=1); ax.text(0.5, 6, "nivel nominal 5 %", color=TEXTO2, fontsize=8, ha="center")
ax.set_ylabel("rechazos de H$_0$ verdadera (%)"); ax.set_ylim(0, 45); ax.grid(axis="x", visible=False)
nota(fig, "1500 trayectorias AR(1), φ = 0.65, n = 240, L = 12")
fig.tight_layout(); guardar(fig, "cap30", "fig01_rechazos")
print("ok")

# ---------------------------------------------------------------- cap. 31
r = M.cap31()
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.2), gridspec_kw={"width_ratios": [1.7, 1]})
for i, (k, c) in enumerate([("Media", NARANJA), ("AR(1)", AZUL)]):
    e = r["res"][k]
    axs[i, 0].plot(np.arange(1, len(e) + 1), e, color=c, lw=0.8)
    axs[i, 0].set_title(f"Residuos: {k}"); axs[i, 0].set_ylabel("residuo")
    a = M.acf_res(e, 12); k_ = np.arange(1, 13)
    axs[i, 1].axhspan(-1.96 / np.sqrt(len(e)), 1.96 / np.sqrt(len(e)), color="#e6e6e6", zorder=0)
    axs[i, 1].vlines(k_, 0, a, color=c, lw=2); axs[i, 1].plot(k_, a, "o", color=c, ms=4)
    axs[i, 1].axhline(0, color=TEXTO2, lw=0.6); axs[i, 1].set_ylim(-0.25, 0.85)
    axs[i, 1].set_title(f"ACF: {k}")
axs[1, 0].set_xlabel("observación"); axs[1, 1].set_xlabel("rezago")
nota(fig, "Bandas grises: ±1.96/√n, referencias puntuales")
fig.tight_layout(); guardar(fig, "cap31", "fig01_residuos")

# ---------------------------------------------------------------- cap. 32
r = M.cap32()
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
axs[0].plot(r["x"], r["e"], "o", color=NARANJA, ms=2.5, alpha=0.7); axs[0].set_title("Residuo MCO")
axs[1].plot(r["x"], r["z"], "o", color=AZUL, ms=2.5, alpha=0.7); axs[1].set_title("Residuo MCP / σ")
for ax in axs:
    ax.axhline(0, color=TEXTO2, lw=0.8); ax.set_xlabel("predictor")
nota(fig, "Escala σ conocida por simulación (oráculo)")
fig.tight_layout(); guardar(fig, "cap32", "fig01_embudo")

# ---------------------------------------------------------------- cap. 33
T = M.cap33()["tabla"]
fig, ax = plt.subplots(figsize=(7.0, 2.8))
for col, lab, c, mk in [(2, "AIC", AZUL, "o"), (3, "BIC", NARANJA, "s"), (4, "AICc", VIOLETA, "^")]:
    ax.plot(T[:, 0], T[:, col] - T[:, col].min(), marker=mk, color=c, label=lab)
ax.set_xlabel("orden AR"); ax.set_ylabel("diferencia respecto al mínimo")
ax.legend(fontsize=8); nota(fig, "AR(2) simulado; 294 objetivos comunes")
fig.tight_layout(); guardar(fig, "cap33", "fig01_criterios")

# ---------------------------------------------------------------- cap. 34
r = M.cap34()
fig, ax = plt.subplots(figsize=(7.0, 2.8))
for v, lab, c, mk in zip(r["prueba"], M.METODOS34, [AQUA, VIOLETA, NARANJA], ["o", "s", "^"]):
    ax.plot(M.H34, v, marker=mk, color=c, label=lab)
ax.set_xticks(M.H34); ax.set_xlabel("horizonte (meses)"); ax.set_ylabel("MAE de prueba")
ax.set_ylim(0, 7.5); ax.legend(fontsize=8, ncol=3, loc="upper left")
nota(fig, "20 orígenes comunes de prueba (96 a 115)")
fig.tight_layout(); guardar(fig, "cap34", "fig01_horizontes")
print("ok 31-34")

# ------------------------------------------------ cap. 30, potencia (v0.19)
r = M.potencia30()
fig, ax = plt.subplots(figsize=(7.0, 3.0))
for (k, c, mk) in (("t i.i.d.", NARANJA, "s"), ("HAC", AZUL, "o"), ("oráculo", AQUA, "^")):
    lab = {"HAC": "HAC (L = 12)", "oráculo": "normal, varianza conocida"}.get(k, k)
    ax.plot(r["medias"], r["tasas"][k], marker=mk, ms=4, color=c, label=lab)
ax.axhline(5, color=TEXTO2, lw=0.8, ls=":")
ax.set_xlabel("media generadora"); ax.set_ylabel("rechazos de $H_0$ (%)"); ax.set_ylim(0, 100)
ax.legend(fontsize=8, loc="upper left")
nota(fig, "3000 series AR(1), φ = 0.65, n = 240, semilla 3013")
fig.tight_layout(); guardar(fig, "cap30", "fig02_potencia")
print("ok 30 v0.19")

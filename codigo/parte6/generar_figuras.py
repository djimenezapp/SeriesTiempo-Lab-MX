"""Figuras de los capítulos 35–43 (Parte VI)."""
import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from estilo_figuras import AZUL, NARANJA, AQUA, TEXTO, TEXTO2, guardar, nota
import procesamiento_senales as S

VIOLETA = "#6a4ce2"
CLARO = "#9cc4f0"

# ---------------------------------------------------------------- cap. 35
r = S.cap35()
fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.4), gridspec_kw={"height_ratios": [1, 1.2]})
tf = np.linspace(0, 1, 1000); tm = np.arange(11) / 10
axs[0].plot(tf, np.cos(2 * np.pi * 3 * tf), color=AZUL, label="3 Hz")
axs[0].plot(tf, np.cos(2 * np.pi * 7 * tf), color=NARANJA, lw=1, label="7 Hz")
axs[0].plot(tm, np.cos(2 * np.pi * 3 * tm), "o", color=TEXTO, ms=5, label="muestras a 10 Hz")
axs[0].set_xlabel("segundos"); axs[0].set_ylabel("amplitud"); axs[0].set_title("Aliasing")
axs[0].legend(loc="lower right", ncol=3, fontsize=7.5)
k = np.arange(len(r["x"]))
axs[1].plot(k, r["x"], color=CLARO, lw=0.9, label="Observado")
axs[1].plot(r["ix"], r["suave"][r["ix"]], color=NARANJA, lw=1.5, label="Media causal (5)")
axs[1].plot(k, r["s"], color=TEXTO, lw=1.3, ls="--", label="Componente limpia")
axs[1].set_xlabel("muestra"); axs[1].set_ylabel("amplitud"); axs[1].set_title("Suavizado causal")
axs[1].legend(loc="upper right", ncol=3, fontsize=7.5); axs[1].set_ylim(-2.6, 3.0)
nota(fig, "Señales simuladas")
fig.tight_layout(); guardar(fig, "cap35", "fig01_aliasing_sma")

# ---------------------------------------------------------------- cap. 36
r = S.cap36(); f = r["f"]
fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.2))
axs[0].vlines(f, 0, r["A"], color=AZUL, lw=1.6); axs[0].set_xlim(-0.5, 20)
axs[0].set_xlabel("Hz"); axs[0].set_ylabel("amplitud"); axs[0].set_title("Tonos alineados (bins 0, 20 y 48)")
m = (f >= 2) & (f <= 9)
axs[1].plot(f[m], r["A_rect"][m], "o-", color=NARANJA, ms=3.5, label="Rectangular")
axs[1].plot(f[m], r["A_hann"][m], "s-", color=VIOLETA, ms=3.5, label="Hann")
axs[1].axvline(5.3, color=TEXTO2, ls=":", lw=1)
axs[1].set_xlabel("Hz"); axs[1].set_ylabel("amplitud"); axs[1].set_title("Fuga de un tono de 5.3 Hz")
axs[1].legend(fontsize=8)
nota(fig, "fs = 64 Hz, N = 256, Δf = 0.25 Hz")
fig.tight_layout(); guardar(fig, "cap36", "fig01_espectro")

# ---------------------------------------------------------------- cap. 37
r = S.cap37()
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
n = np.arange(25)
axs[0].vlines(n, 0, r["h"][:25], color=AZUL, lw=2); axs[0].plot(n, r["h"][:25], "o", color=AZUL, ms=3.5)
axs[0].set_xlabel("muestra"); axs[0].set_ylabel("h[n]"); axs[0].set_title("Respuesta al impulso")
axs[1].plot(r["w"] / np.pi, np.abs(r["H"]), color=NARANJA, lw=1.8)
axs[1].set_xlabel("frecuencia (fracción de π)"); axs[1].set_ylabel("ganancia"); axs[1].set_title(r"$|H(e^{i\omega})|$")
nota(fig, "H(z) = 0.2 / (1 − 0.8 z⁻¹)")
fig.tight_layout(); guardar(fig, "cap37", "fig01_respuesta")

# ---------------------------------------------------------------- cap. 38
r = S.cap38()
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.semilogy(r["f"][1:], r["p"][1:], color=CLARO, lw=0.7, label="Periodograma")
ax.semilogy(r["fw"][1:], r["pw"][1:], color=NARANJA, lw=1.8, label="Welch (256, Hann)")
ax.set_xlabel("frecuencia (Hz)"); ax.set_ylabel("densidad (unidad²/Hz)"); ax.legend(fontsize=8)
nota(fig, "Tono de 5 Hz y ruido; 2048 muestras a 64 Hz")
fig.tight_layout(); guardar(fig, "cap38", "fig01_psd")

# ---------------------------------------------------------------- cap. 39
r = S.cap39()
fig, ax = plt.subplots(figsize=(7.0, 3.0))
pw = r["pw"].copy()
ax.semilogy(r["fw"], pw, color=CLARO, lw=1.2, label="Welch")
ax.semilogy(r["f"], r["S0"], color=TEXTO, lw=1.6, ls="--", label="AR verdadero")
ax.semilogy(r["f"], r["S"], color=NARANJA, lw=1.6, label="Yule–Walker")
ax.set_xlabel("ciclos por muestra"); ax.set_ylabel("densidad unilateral"); ax.legend(fontsize=8)
nota(fig, "AR(2) con polos de módulo 0.93 en 0.14 ciclos/muestra")
fig.tight_layout(); guardar(fig, "cap39", "fig01_ar_espectral")

# ---------------------------------------------------------------- cap. 40
r = S.cap40(); idx = r["idx"]; sel = (idx >= 600) & (idx < 675)
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.plot(idx[sel], r["y"][idx[sel]], color=CLARO, lw=1, label="Medición")
ax.plot(idx[sel], r["s"][idx[sel]], color=TEXTO, lw=1.6, ls="--", label="Señal limpia")
ax.plot(idx[sel], r["pred"][sel], color=NARANJA, lw=1.6, label="Wiener FIR")
ax.set_xlabel("muestra de prueba"); ax.set_ylabel("amplitud"); ax.legend(ncol=3, fontsize=8, loc="upper left")
ax.set_ylim(top=ax.get_ylim()[1] + 0.8)
nota(fig, "Primeras 75 muestras de prueba")
fig.tight_layout(); guardar(fig, "cap40", "fig01_wiener")

# ---------------------------------------------------------------- cap. 41
r = S.cap41(); t = np.arange(240); sd = np.sqrt(r["P"])
fig, ax = plt.subplots(figsize=(7.0, 3.2))
for a0, a1 in [(80, 100), (170, 180)]:
    ax.axvspan(a0 - 0.5, a1 - 0.5, color="#f1f1f1", zorder=0)
ax.fill_between(t, r["M"] - 1.96 * sd, r["M"] + 1.96 * sd, color=NARANJA, alpha=0.18, lw=0, label="95 % condicional")
ax.plot(t, r["y"], "o", color=CLARO, ms=2.5, label="Medición")
ax.plot(t, r["x"], color=TEXTO, lw=1.4, ls="--", label="Estado real")
ax.plot(t, r["M"], color=NARANJA, lw=1.6, label="Kalman")
ax.set_xlabel("tiempo"); ax.set_ylabel("nivel"); ax.set_ylim(-9, 4.5); ax.legend(ncol=4, fontsize=7.5, loc="lower left")
nota(fig, "Sombreado gris: intervalos sin medición")
fig.tight_layout(); guardar(fig, "cap41", "fig01_kalman")

# ---------------------------------------------------------------- cap. 42
r = S.cap42(); t = np.arange(len(r["y"]))
fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
axs[0].plot(t, r["y"], color=CLARO, lw=1, label="Observado")
axs[0].plot(t, r["tend"], color=TEXTO, lw=1.4, ls="--", label="Tendencia real")
axs[0].plot(t, r["tau"], color=NARANJA, lw=1.6, label="HP bilateral")
axs[0].plot(r["ix"], r["extremo"], color=VIOLETA, lw=1.4, label="Extremo disponible")
axs[0].set_ylabel("nivel"); axs[0].legend(ncol=2, fontsize=7.5, loc="upper left")
axs[1].plot(r["ix"], r["rev"], color=AZUL, lw=1.4); axs[1].axhline(0, color=TEXTO2, lw=0.8)
axs[1].set_ylabel("revisión"); axs[1].set_xlabel("trimestre simulado")
nota(fig, "λ = 1600; revisión = bilateral − extremo")
fig.tight_layout(); guardar(fig, "cap42", "fig01_hp")

# ---------------------------------------------------------------- cap. 43
r = S.cap43(); n = np.arange(512)
fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.2), gridspec_kw={"height_ratios": [1.5, 1]})
axs[0].plot(n, r["x"], color=CLARO, lw=0.8, label="Observado")
axs[0].plot(n, r["s"], color=TEXTO, lw=1.4, ls="--", label="Señal")
axs[0].plot(n, r["z"], color=NARANJA, lw=1.5, label="Haar suave")
axs[0].set_ylabel("amplitud"); axs[0].legend(ncol=3, fontsize=7.5, loc="upper right")
axs[0].set_ylim(top=6)
d1 = r["d1"]; k = np.arange(len(d1)) * 2
axs[1].vlines(k, 0, d1, color=AZUL, lw=1); axs[1].plot(k, d1, "o", color=AZUL, ms=2)
axs[1].set_ylabel("detalle nivel 1"); axs[1].set_xlabel("muestra")
nota(fig, "Cinco niveles Haar; umbral universal suave")
fig.tight_layout(); guardar(fig, "cap43", "fig01_haar")
print("ok")

# ------------------------------------------------ v0.19: cap. 35 escalón
r = S.escalon35(); k = np.arange(len(r["x"]))
fig, ax = plt.subplots(figsize=(7.0, 2.9))
ax.plot(k, r["x"], color=CLARO, lw=0.9, label="observada")
ax.plot(k, r["s"], color=TEXTO, lw=1.4, label="escalón")
ax.plot(k, r["filtros"][3]["y"], color=AZUL, lw=1.3, label="M = 3")
ax.plot(k, r["filtros"][11]["y"], color=NARANJA, lw=1.5, label="M = 11")
ax.set_xlim(60, 140); ax.set_xlabel("muestra"); ax.set_ylabel("amplitud")
ax.legend(fontsize=8, loc="upper left", ncol=2)
nota(fig, "Escalón de altura 5 con ruido de desviación 0.8; semilla 3511")
fig.tight_layout(); guardar(fig, "cap35", "fig02_escalon")

# ------------------------------------------------ v0.19: cap. 36 dos tonos
r = S.ventanas36()
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
for ax, N, c in zip(axs, (100, 800), (AZUL, NARANJA)):
    d = r[N]; b = (d["f"] >= 8) & (d["f"] <= 12.5)
    ax.plot(d["f"][b], d["X"][b], color=c, marker="o" if N == 100 else None, ms=3)
    for f0 in (10, 10.5):
        ax.axvline(f0, color=TEXTO2, lw=0.7, ls=":")
    ax.set_title(f"N = {N}, separación {100 / N:g} Hz"); ax.set_xlabel("Hz")
axs[0].set_ylabel("amplitud (Hann)")
nota(fig, "Tonos de 10 y 10.5 Hz, amplitudes 1 y 0.75, fs = 100 Hz")
fig.tight_layout(); guardar(fig, "cap36", "fig02_ventanas")

# ------------------------------------------------ v0.19: cap. 38 ruptura
r = S.ruptura38()
fig, ax = plt.subplots(figsize=(7.0, 2.9))
bordes = np.logspace(np.log10(r["ruido"]["f"][1]), np.log10(32), 40)
for (k, c) in (("salto", NARANJA), ("ruido", TEXTO2), ("diferencias", AZUL)):
    d = r[k]; idx = np.digitize(d["f"], bordes)
    fm = [d["f"][idx == i].mean() for i in range(1, len(bordes)) if np.any(idx == i)]
    pm = [d["p"][idx == i].mean() for i in range(1, len(bordes)) if np.any(idx == i)]
    ax.loglog(fm, pm, color=c, lw=1.4, marker="o", ms=2.5, label=k)
ax.set_xlabel("frecuencia (Hz)"); ax.set_ylabel("PSD (unidad²/Hz)")
ax.legend(fontsize=8, loc="upper right", ncol=3)
nota(fig, "Promedios del periodograma en bandas logarítmicas; 2048 muestras a 64 Hz; semilla 3813")
fig.tight_layout(); guardar(fig, "cap38", "fig02_ruptura")

# ------------------------------------------------ v0.19: cap. 41 suavizador
r = S.suavizador41(); t = np.arange(len(r["x"]))
fig, ax = plt.subplots(figsize=(7.0, 2.9))
ax.plot(t, r["y"], ".", color=CLARO, ms=2.5, label="observación")
ax.plot(t, r["x"], color=TEXTO, lw=1.3, label="estado")
ax.plot(t, r["M"], color=AZUL, lw=1.1, label="filtrado")
ax.plot(t, r["Ms"], color=NARANJA, lw=1.4, label="suavizado RTS")
ax.set_xlabel("tiempo"); ax.set_ylabel("nivel"); ax.legend(fontsize=8, ncol=2, loc="lower left")
nota(fig, "Nivel local, Q = 0.09, R = 1, semilla 4113")
fig.tight_layout(); guardar(fig, "cap41", "fig02_suavizador")
print("ok v0.19 35-41")

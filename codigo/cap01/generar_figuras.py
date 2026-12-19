"""
Capítulo 1 — Figuras del capítulo.

Requiere haber ejecutado antes generar_datos.py.
Uso:
    python generar_figuras.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DATOS, FIGS = RAIZ / "datos", RAIZ / "figuras" / "cap01"
FIGS.mkdir(parents=True, exist_ok=True)

AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
TEXTO, TEXTO2, REJILLA = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.6,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2,
    "lines.linewidth": 1.4, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 200,
})
rng = np.random.default_rng(7)


def guardar(fig, nombre):
    fig.savefig(FIGS / f"{nombre}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1.1
def fig_ejemplos():
    metro = pd.read_csv(DATOS / "metro_afluencia_simulada.csv", parse_dates=["fecha"])
    pm = pd.read_csv(DATOS / "pm25_simulado.csv", parse_dates=["fecha"])
    casos = pd.read_csv(DATOS / "casos_respiratorios_simulados.csv", parse_dates=["semana"])
    ipc = pd.read_csv(DATOS / "indice_precios_simulado.csv", parse_dates=["fecha"])
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8))
    m = metro[metro.fecha < "2024-04-01"]
    ax[0, 0].plot(m.fecha, m.afluencia_mill, color=AZUL, lw=1.1)
    ax[0, 0].set_title("(a) Afluencia diaria del Metro")
    ax[0, 0].set_ylabel("millones de pasajeros")
    ax[0, 1].plot(pm.fecha, pm.pm25, color=AZUL, lw=0.8)
    ax[0, 1].set_title("(b) PM2.5 promedio diario")
    ax[0, 1].set_ylabel("µg/m³")
    ax[1, 0].plot(casos.semana, casos.casos / 1000, color=AZUL)
    ax[1, 0].set_title("(c) Casos semanales")
    ax[1, 0].set_ylabel("miles de casos")
    ax[1, 1].plot(ipc.fecha, ipc.indice, color=AZUL)
    ax[1, 1].set_title("(d) Índice de precios mensual")
    ax[1, 1].set_ylabel("índice (ene-2015 = 100)")
    for a in ax.flat:
        a.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
        a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(a.xaxis.get_major_locator()))
    fig.text(0.99, -0.01, "Datos simulados con fines didácticos", ha="right",
             color=TEXTO2, fontsize=7.5, style="italic")
    fig.tight_layout()
    guardar(fig, "fig01_ejemplos")


# ---------------------------------------------------------------- Fig 1.2
def serie_laboratorio():
    """Serie mensual del laboratorio (sección 1.9): misma semilla y parámetros."""
    rng_lab = np.random.default_rng(42)
    t = np.arange(60)
    fechas = pd.date_range("2021-01-01", periods=60, freq="MS")
    tendencia = 40 + 0.45 * t
    estacion = 8 * np.sin(2 * np.pi * t / 12)
    ruido = rng_lab.normal(0, 2, len(t))
    return fechas, tendencia, estacion, ruido


def fig_componentes():
    f, T, S, R = serie_laboratorio()
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 6.0), sharex=True)
    datos = [(T + S + R, r"Serie observada  $y_t = T_t + S_t + R_t$"),
             (T, r"Tendencia  $T_t = 40 + 0.45\,t$"),
             (S, r"Estacionalidad  $S_t = 8\,\sin(2\pi t/12)$"),
             (R, r"Componente irregular  $R_t \sim N(0,\,2^2)$")]
    for a, (v, titulo) in zip(ax, datos):
        a.plot(f, v, color=AZUL)
        a.set_title(titulo, fontsize=9.5)
    ax[0].plot(f, T, color=TEXTO2, lw=1, ls="--")
    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.text(0.99, -0.005, "Serie simulada", ha="right", color=TEXTO2, fontsize=7.5, style="italic")
    fig.tight_layout()
    guardar(fig, "fig02_componentes")


# ---------------------------------------------------------------- Fig 1.3
def fig_aditivo_multiplicativo():
    t = np.arange(96)
    T = 50 + 1.2 * t
    est = np.sin(2 * np.pi * t / 12)
    e = rng.normal(0, 1, 96)
    adit = T + 12 * est + 2 * e
    mult = T * (1 + 0.18 * est) * (1 + 0.02 * e)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    ax[0].plot(t, adit, color=AZUL)
    ax[0].set_title("(a) Aditivo: amplitud constante")
    ax[1].plot(t, mult, color=AZUL)
    ax[1].set_title("(b) Multiplicativo: amplitud creciente")
    for a in ax:
        a.plot(t, T, color=TEXTO2, lw=1, ls="--")
        a.set_xlabel("t")
    ax[0].annotate("tendencia", xy=(80, T[80]), xytext=(62, T[80] - 55),
                   color=TEXTO2, fontsize=8, arrowprops=dict(arrowstyle="-", color=TEXTO2, lw=0.6))
    fig.tight_layout()
    guardar(fig, "fig03_aditivo_multiplicativo")


# ---------------------------------------------------------------- Fig 1.4
def fig_ruido_caminata():
    n = 200
    eps = rng.normal(0, 1, n)
    rw = np.cumsum(eps)
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.0), sharex=True)
    ax[0].plot(eps, color=AZUL, lw=1)
    ax[0].axhline(0, color=TEXTO2, lw=0.8)
    ax[0].set_title(r"(a) Ruido blanco  $\varepsilon_t \sim N(0,1)$")
    ax[1].plot(rw, color=NARANJA, lw=1.2)
    ax[1].axhline(0, color=TEXTO2, lw=0.8)
    ax[1].set_title(r"(b) Caminata aleatoria con los mismos choques  $y_t = y_{t-1} + \varepsilon_t$")
    ax[1].set_xlabel("t")
    fig.text(0.99, -0.005, "Series simuladas", ha="right", color=TEXTO2, fontsize=7.5, style="italic")
    fig.tight_layout()
    guardar(fig, "fig04_ruido_caminata")


# ---------------------------------------------------------------- Fig 1.7
def fig_evaluacion():
    f, T, S, R = serie_laboratorio()
    y = pd.Series(T + S + R, index=f)
    tr, te = y.iloc[:-12], y.iloc[-12:]
    ingenuo = np.repeat(tr.iloc[-1], 12)
    estacional = tr.iloc[-12:].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(tr.index, tr, color=AZUL, label="Entrenamiento (48 meses)")
    ax.plot(te.index, te, color=TEXTO, lw=1.6, label="Prueba observada (12 meses)")
    ax.plot(te.index, ingenuo, color=NARANJA, ls="--", lw=1.6, label="Ingenuo")
    ax.plot(te.index, estacional, color=AQUA, ls="-.", lw=1.6, label="Ingenuo estacional")
    ax.axvline(te.index[0] - pd.Timedelta(days=15), color=TEXTO2, lw=0.8, ls=":")
    ax.text(te.index[0] - pd.Timedelta(days=25), y.min(), "origen T", ha="right",
            va="bottom", fontsize=8, color=TEXTO2)
    ax.set_ylabel("unidades simuladas")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    guardar(fig, "fig07_evaluacion")


# ---------------------------------------------------------------- Fig 1.5
def fig_ejemplo_mano():
    y = np.array([12, 15, 14, 18, 20, 19, 23, 25, 24, 28])
    t = np.arange(1, 11)
    ma = pd.Series(y).rolling(3, center=True).mean()
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.plot(t, y, "-o", color=AZUL, ms=5, label="$y_t$ observada")
    ax.plot(t, ma, "-s", color=NARANJA, ms=4.5, label="media móvil centrada (3)")
    ax.axhline(y.mean(), color=TEXTO2, lw=0.9, ls="--")
    ax.text(10.15, y.mean(), r"$\bar y = 19.8$", va="center", fontsize=8, color=TEXTO2)
    ax.set_xticks(t)
    ax.set_xlabel("t (trimestre)")
    ax.set_ylabel("ventas (miles de piezas)")
    ax.legend(loc="upper left")
    ax.set_xlim(0.6, 11)
    fig.tight_layout()
    guardar(fig, "fig05_ejemplo_mano")


# ---------------------------------------------------------------- Fig 1.6
def fig_metro_semana():
    metro = pd.read_csv(DATOS / "metro_afluencia_simulada.csv", parse_dates=["fecha"])
    metro["dia"] = metro.fecha.dt.dayofweek
    prom = metro.groupby("dia").afluencia_mill.mean()
    dias = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    barras = ax.bar(dias, prom.values, color=AZUL, width=0.6)
    for b, v in zip(barras, prom.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center",
                fontsize=8, color=TEXTO)
    ax.set_ylabel("millones de pasajeros")
    ax.set_title("Afluencia promedio por día de la semana")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, prom.max() * 1.15)
    fig.text(0.99, -0.01, "Datos simulados", ha="right", color=TEXTO2, fontsize=7.5, style="italic")
    fig.tight_layout()
    guardar(fig, "fig06_metro_semana")


if __name__ == "__main__":
    fig_ejemplos()
    fig_componentes()
    fig_aditivo_multiplicativo()
    fig_ruido_caminata()

    fig_metro_semana()
    fig_evaluacion()
    print("Figuras guardadas en", FIGS)

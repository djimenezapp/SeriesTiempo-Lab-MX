"""Estilo común de figuras del libro (paleta validada, modo claro)."""
from pathlib import Path
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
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


def guardar(fig, capitulo, nombre):
    carpeta = RAIZ / "figuras" / capitulo
    carpeta.mkdir(parents=True, exist_ok=True)
    fig.savefig(carpeta / f"{nombre}.pdf")
    plt.close(fig)


def nota(fig, texto="Datos simulados"):
    fig.text(0.99, -0.01, texto, ha="right", color=TEXTO2, fontsize=7.5, style="italic")


def serie_laboratorio():
    """Serie mensual sintética del libro (semilla 42, 60 meses)."""
    import numpy as np, pandas as pd
    rng = np.random.default_rng(42)
    t = np.arange(60)
    return pd.Series(40 + 0.45 * t + 8 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 60),
                     index=pd.date_range("2021-01-01", periods=60, freq="MS"), name="valor")

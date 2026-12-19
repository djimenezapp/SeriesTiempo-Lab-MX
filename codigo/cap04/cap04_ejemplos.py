"""Capítulo 4 — Estadística descriptiva temporal: listados del capítulo."""
import numpy as np
import pandas as pd

y = np.array([10, 12, 15, 18, 20, 22, 25, 28])
s = pd.Series(y, index=pd.date_range("2026-01-01", periods=8, freq="D"))
print(s.describe().round(4))
print(pd.DataFrame({"media3": s.rolling(3).mean(),
                    "desv3": s.rolling(3).std(ddof=1)}).round(3))
z = y - y.mean()
rho1 = (z[1:] @ z[:-1]) / (z @ z)
print("rho1 =", round(rho1, 4))
mad = np.median(np.abs(y - np.median(y)))
print("mediana =", np.median(y), "| MAD =", mad, "| IQR =", np.subtract(*np.percentile(y, [75, 25])))

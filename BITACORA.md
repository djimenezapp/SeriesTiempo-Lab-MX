# Bitácora del proyecto

## v0.25 — 20 dic 2026
Se escriben los caps. 63–67 (Parte X, proyectos integradores) a partir de la v0.21 del autor: el manuscrito queda
completo (67 capítulos, apéndices A–J). Rúbrica común de los proyectos al final del cap. 67.
- `codigo/parte10/proyectos.py`: Ridge global de afluencia, SEIRD por tramos con solve_ivp, Poisson con triángulo
  de notificación y nowcast, modelo espacial de PM2.5 y EWMA frente a GARCH.
- Se reproducen exactamente los caps. 64 (máximos 16 843.88 el día 100 y 769.68 el día 134) y 67 (lambda 0.90,
  QLIKE 0.7951/0.7137, RMSE 0.4324/0.1561). Los caps. 63, 65 y 66 usan generadores propios porque la v0.21 no
  detalla los suyos; sus cifras difieren de las del autor y las conclusiones cualitativas se mantienen (en el 66 la
  estación B también empeora ligeramente con el modelo espacial).
- FIX del cap. 67: los valores del 14 y del 18 de dic. de 2026 (19.8735 y 20.0927) se cotejaron con las páginas
  de Banxico; los del 15, 16 y 17 se tomaron de la v0.21 y conviene verificarlos en el SIE antes de publicar.
- Apéndice J: solucionario de los caps. 63–67 (`codigo/soluciones/soluciones_parte10.py`).
- Bibliografía: SEMOVI, Anderson y May, DGE, SEDEMA (RAMA), Banxico (FIX) y Patton.

## v0.24 — 20 dic 2026
Se escriben los caps. 58–62 (Parte IX, temas avanzados) a partir de la v0.21 del autor, con proyecto integrador y
rúbrica al final del cap. 62.
- `codigo/parte9/temas_avanzados.py`: bootstrap estacionario, intervalos conformes con radio constante y escalado,
  STAR en rejilla 5x5 con índice de Moran, agregación combinable por bloques y artefacto JSON servido en 127.0.0.1.
- Se reproducen exactamente las cifras del autor en los caps. 58, 59, 60 y 62 (semillas 58, 59, 60 y 62). En el
  cap. 61 el generador es propio (suma 1 881 606, media 5.2267; el autor reporta 1 890 671 y 5.2519).
- El artefacto se guarda en `datos/cap62_modelo.json`; el validador también rechaza horizontes distintos de 1.
- Apéndice I: solucionario de los caps. 58–62 (`codigo/soluciones/soluciones_parte9.py`).
- Bibliografía: Politis y Romano, Yoon et al., Xu y Xie, Pfeifer y Deutsch, Moran, Zaharia et al., Spark, Sculley et al.

## v0.23 — 20 dic 2026
Se escriben los caps. 55–57 (CNN causal, atención y modelos fundacionales) a partir de la v0.21 del autor; la Parte
VIII queda completa, con proyecto integrador y rúbrica al final del cap. 57.
- `codigo/parte8/modelos_avanzados.py`: CNN dilatada de 505 parámetros (kernel 3, dilataciones 1 y 4), cabeza de
  atención de 109 y transferencia Ridge anclada; gradientes explícitos verificados por derivada direccional.
- Resultados (autor entre paréntesis): CNN prueba 0.1851 (0.1844), atención 0.2622 (0.2991), transferencia
  congelada/adaptada/local/persistencia 0.4067/0.3547/0.3863/0.4994 (0.3431/0.2826/0.2644/0.5048).
- Solucionario de los caps. 55–57 añadido al apéndice H, que ahora cubre toda la Parte VIII.
- Bibliografía: Bai et al., Vaswani et al., Das et al. (TimesFM), Ansari et al. (Chronos).

## v0.22 — 19 dic 2026
Se escriben los caps. 51–54 (Parte VIII: MLP, RNN, LSTM y GRU) a partir de la v0.21 del autor, con su estilo
ampliado (objetivos, derivaciones, ejemplo, laboratorio, ejercicios en tres bloques y proyecto).
- No hay PyTorch en el entorno (el índice de PyTorch está bloqueado), así que `codigo/parte8/redes_numpy.py`
  implementa las cuatro redes con gradientes explícitos, verificados con diferencias centrales (error relativo
  ≤ 1.4e-7), Adam, recorte de norma 5 y selección por MSE de validación. La serie (ciclos 24 y 7, ruido 0.2, semilla
  54) coincide con la del autor: el ingenuo de 24 pasos da 0.6569 exacto.
- Laboratorio base (24 rezagos, 16 unidades, 100 épocas), MAE de prueba: MLP 0.1744, RNN 0.1713, LSTM 0.1912,
  GRU 0.1770 (el autor reporta, con PyTorch de una edición previa, 0.1728, 0.1948, 0.3156 y 0.2472).
- Apéndice H (`backmatter/solucionario_parte8.tex`) y `codigo/soluciones/soluciones_parte8.py`; cifras propias, con
  el mismo diseño que el autor (65 épocas, semillas 54–56, AR(36) con semilla 53).
- Bibliografía: Rumelhart et al., Elman, Pascanu et al., Hochreiter–Schmidhuber, Cho et al., Kingma–Ba.

## v0.21 — 19 dic 2026
Se integra la v0.21 del autor (491 pp.). Cambian los caps. 43–54; los 51–54 aún no forman parte de este libro.
- Subsecciones nuevas: 43 (detección y umbral universal), 44 (disponibilidad y separación), 45 (contracción SVD;
  selección justa), 46 (ganancia de un corte), 47 (regularización de hoja), 48 (rango armónico y eventos),
  49 (recurrencia, banda, soft-DTW; asignación inductiva y ARI), 50 (ecos, calibración por rangos, eventos).
- Secciones con figura: 46.6 cambio de régimen (bosque 1.6054→12.3776, Ridge 1.7088→8.0318), 48.7 ruptura no
  prevista (5.7520; 7.1886 congelado frente a 3.0923 reestimado, exacto al autor) y 50.2.1 detectores y ecos.
- Caps. 49 y 50: ejercicios reescritos como en el autor (13 cada uno); se conservan los generadores propios, así que
  sus cifras difieren de las del autor.
- Apéndice G (`backmatter/solucionario_parte7.tex`) y `codigo/soluciones/soluciones_parte7.py`. Coinciden con el
  autor 43, 44, 45, 48 y la mayor parte de 46–47 (diferencias pequeñas de scikit-learn 1.9.1).
- Bibliografía: Bergmeir–Hyndman–Koo, Cawley–Talbot, Cuturi–Blondel.

## v0.19 — 19 dic 2026
Se integra la v0.19 del autor (464 pp.). Caps. 1–18 y 43–67 sin cambios; los caps. 19–42 añaden desarrollos y la
obra suma solucionarios de los caps. 19–42. (No hubo v0.16–v0.18 de este proyecto.)
- 36 subsecciones nuevas en los caps. 19–42 (Lyapunov, momentos del MA(1), covarianza entre horizontes,
  varianza a largo plazo de ARIMA, verosimilitud exacta, raíces estacionales, caminata estacional, Prais–Winsten,
  propagación de un predictor, covarianzas VAR, cuarto momento GARCH, Gauss–Markov generalizado, perfil
  analítico AR(1), tamaño efectivo, solapamiento de errores, HC2/HC3, cobertura heterogénea, umbral AIC/BIC y
  pesos de Akaike, Diebold–Mariano, pérdida pinball, polos conjugados, estabilidad interna, ji cuadrada del
  periodograma, resonancia AR(2), identificación espectral, Wiener poblacional, varios sensores, RTS, HP como MAP).
- Secciones nuevas con figura: 24.6.1 (cuatro orígenes, semilla 2411), 30.7.1 (potencia, 3013), 35.7 (escalón,
  3511), 36.7 (ventanas, dos tonos), 38.8 (ruptura, 3813), 41.7 (suavizador RTS, 4113). Todas reproducen
  **exactamente** las cifras del autor. "Comparaciones válidas" pasa antes del laboratorio en el cap. 22.
- Apéndices D–F (`backmatter/solucionario_parte4..6.tex`) y scripts `codigo/soluciones/soluciones_parte4..6.py`.
  Casi todas las cifras coinciden con las del autor; difieren por generador propio 21.5 (semillas 2100–2119),
  25.7–25.9, 26.7–26.8, 31.6, 31.8, 32.6, 39.6–39.7 y 41.6.
- Preguntas añadidas para cubrir el solucionario del autor en los caps. 21–24, 26–28, 39, 41 y 42; ejercicios de
  programación 37.9 y 41.7 sustituidos y 38.10 añadido (cancelación polo-cero, RTS, ruptura de nivel).
- Bibliografía: Bollerslev–Wooldridge, Diebold–Mariano, Gardner–Harvey–Phillips, Granger, Harris, Hylleberg et al.,
  Rauch–Tung–Striebel.

## v0.15 — 19 dic 2026
Se integra la v0.15 del autor (417 pp.). Caps. 19–66 sin cambios de contenido; los caps. 1–18 añaden desarrollos y
la obra cierra con solucionarios de las Partes I, II y III. (No hubo v0.14 de este proyecto.)
- 21 subsecciones nuevas en los caps. 1–18 (pérdida y pronóstico óptimo, retraso de filtros causales, unicidad y
  ortogonalidad de MCO, AR(1) por iteración, varianza de la media, auditoría a fecha de corte, puntuación de
  intervalo, cancelación estacional, ortogonalidad armónica, deducción lognormal, deriva estimada, ADF aumentada,
  Durbin–Levinson, media condicional y orígenes móviles, forma matricial, dependencia inducida, SES como
  ARIMA(0,1,1), propagación amortiguada, identificabilidad de Holt–Winters).
- Dos experimentos reproducidos exactamente: cobertura del SES (marginal 94.88 %, simultánea 69.3 %; figura
  cap16/fig02) y Holt–Winters con dos mecanismos (MAE agregados 1.609/3.207 y 3.592/1.673; figura cap18/fig02).
- **Parte III cambia de semilla 13 a 314**, la del autor: todas las cifras de los caps. 13–18, sus figuras y las
  diapositivas 13–18 se actualizaron. Ahora gana HW aditivo en MAE/MASE (2.831) y la armónica en RMSE (3.308).
- Apéndices A–C (`backmatter/solucionario_parte1..3.tex`) con las respuestas de preguntas, ejercicios matemáticos y
  de programación de los caps. 1–18, numeradas como en este libro (incluye los ejercicios propios del cap. 1 y
  del cap. 11 que no están en la versión del autor). Scripts en `codigo/soluciones/`.
- Cifras de programación que difieren de las del autor por generador o semilla propios: 1.19, 1.22, 7.9, 8.7–8.9,
  9.7–9.9, 10.7, 11.9–11.10, 12.7–12.9 (las del texto provienen de los scripts de este proyecto).
- El ejercicio de programación 6.8 usa ahora la serie mensual del laboratorio (antes decía Metro).
- Bibliografía: Durbin (1960), Gneiting–Raftery (2007), Levinson (1946), Makridakis et al. (2020).

## v0.13 — 19 dic 2026
La v0.12.1 del autor es idéntica byte por byte a su v0.12. Se integra la Parte VII (caps. 44–50).
- Ingeniería de características (44), Ridge y SVR (45), Random Forest (46), boosting (47), modelos aditivos y
  Prophet (48), clustering con DTW (49) y anomalías (50, con el proyecto integrador de la Parte VII y su rúbrica).
- Módulo `codigo/parte7/aprendizaje_automatico.py` y `codigo/parte7/generar_figuras.py` (7 figuras).
- Generador de demanda reconstruido (AR 0.45 alrededor de 25, seno semanal 5, evento 4, umbral 3 en 29, 799
  innovaciones de desviación 1.6): caps. 44, 45 y 47 (GB) reproducen **exactamente** las cifras del autor.
  Cap. 48 exacto con el tiempo medido en centenas de días.
- Diferencias por versión de scikit-learn (1.9.1): RF val 1.7309/1.4945/1.5076 y prueba 1.6054/2.0368 (autor:
  1.7304/1.4941/1.5104 y 1.6039/2.0360); HistGB 1.3910/1.4431 (autor 1.3797/1.4174). No cambian las elecciones.
- Nuevo: XGBoost 3.4.1, LightGBM 4.7.0 y Prophet 1.6 sí corren aquí. XGBoost val 1.3581, LightGBM 1.4056
  (no cambian la elección); Prophet: val 1.8658 (cps 0.5), prueba MAE 1.2248, RMSE 1.5761.
- Caps. 49 y 50: los generadores del autor no se pueden reconstruir; se usan propios. DTW recupera las dos
  familias (costo 7.1336; euclidiana sólo 56 %). Anomalías: IF precisión 0.40 y sensibilidad 1.0; 10 de 15 falsas
  alarmas son el eco a 24 h de la diferencia estacional (el original reportaba precisión y sensibilidad cero).
- Bibliografía: Breiman, Chen–Guestrin, Drucker et al., Friedman, Ke et al., Liu et al., Sakoe–Chiba,
  Taylor–Letham. requirements.txt amplía scipy, scikit-learn y las bibliotecas opcionales.
- Pendiente: caps. 51–67 de la v0.12 del autor; diapositivas de los caps. 19 en adelante.

## v0.12 — 19 dic 2026
Se integra la Parte VI (caps. 35–43) desde la v0.12 del autor (378 pp., los 67 capítulos; caps. 1–60 idénticos a
su v0.11 salvo un corte de URL en el 57; nuevos 61–67: Big Data, despliegue, Metro, SEIRD, COVID-19,
contaminación y finanzas).
- Señales y muestreo (35), Fourier (36), transformada Z (37), PSD (38), espectro paramétrico (39), Wiener (40),
  Kalman (41), Hodrick–Prescott (42) y wavelet de Haar (43, con el proyecto integrador de la Parte VI y su rúbrica).
- Módulo `codigo/parte6/procesamiento_senales.py` y `codigo/parte6/generar_figuras.py` (9 figuras).
- Los nueve laboratorios reproducen **exactamente** las cifras del autor (semillas 35–43). Datos reconstruidos:
  cap. 35 con 240 muestras y amplitud 1; cap. 39 con rejilla de 1/1024 ciclos; cap. 42 con nivel 20 y ciclo de
  amplitud 2; cap. 43 con niveles 1, 3 y −1 (cambios en 128 y 320) y pulso en 400–415.
- Cap. 38 se amplía con espectros cruzados, coherencia y fase (tema 3.3 del programa, asignado a ese capítulo
  en la guía), con un ejemplo resuelto y un ejercicio de programación.
- Ejemplos a mano y autocontroles verificados: todos correctos.
- Se renombran dos etiquetas duplicadas (eq:normales28, sec:ljungbox31).
- Bibliografía: Burg, Cooley–Tukey, Donoho–Johnstone, Durbin–Koopman, Hamilton (2018), Hodrick–Prescott,
  Kay, Mallat, Oppenheim–Schafer, Ravn–Uhlig, Shannon, Welch, Wiener.
- Pendiente: caps. 44–67 de la v0.12 del autor; diapositivas de los caps. 19 en adelante.

## v0.11 — 19 dic 2026
Se integran los caps. 31–34 desde la v0.11 del autor (342 pp., caps. 1–60; caps. 1–48 idénticos a su v0.9;
nuevos 49–60: clustering y DTW, anomalías, redes neuronales, RNN, LSTM, GRU, TCN, Transformers, modelos
fundacionales, series sintéticas, pronóstico probabilístico y espaciotemporales). Se numera igual que la versión
del autor (no hubo v0.10 propia).
- Completa la Parte V: análisis de residuos (31), heterocedasticidad (32), AIC/BIC/AICc (33) y métricas y
  validación temporal (34, con el proyecto integrador de la Parte V y su rúbrica).
- `codigo/parte5/modelos_estimacion.py` amplía a los caps. 31–34 (Ljung–Box, LM de Koenker, criterios sobre
  objetivos comunes, origen móvil con MASE); cuatro figuras nuevas.
- Los cuatro laboratorios reproducen **exactamente** las cifras del autor (semillas 31–34).
- Ejemplos a mano y autocontroles verificados: todos correctos.
- Se corrige el nombre del tema 2.1.4 en los caps. 28–29 ("Estimación de parámetros en modelos ARMA") y la
  etiqueta del diagnóstico de cuadrados del cap. 27 (pasa a 1.2.4).
- Bibliografía: Breusch y Pagan (1979), Hurvich y Tsai (1989), Koenker (1981), Tashman (2000).
- Pendiente: caps. 35–60 de la v0.11 del autor; diapositivas de los caps. 19 en adelante.

## v0.9 — 19 dic 2026
Se integran los caps. 25–30 desde la v0.9 del autor (291 pp., caps. 1–48; caps. 1–42 idénticos a su v0.8;
nuevos 43–48: wavelets, ingeniería de características, SVR, Random Forest, XGBoost/LightGBM y Prophet).
- Cierra la Parte IV: ARMAX/ARIMAX/SARIMAX (25), VAR y VARX (26), ARCH y GARCH (27, con el proyecto
  integrador de la Parte IV y su rúbrica). Inicia la Parte V: mínimos cuadrados (28), máxima verosimilitud (29)
  e inferencia y p-valores (30).
- Módulo `codigo/parte5/modelos_estimacion.py` y `codigo/parte5/generar_figuras.py` (6 figuras).
- Reproducen **exactamente** las cifras del autor: cap. 25 (semilla 25, 200 de calentamiento), 27 (constante
  = promedio de r² de entrenamiento), 28 (rejilla regular de x), 29 y 30.
- Cap. 26: el generador del VARX del autor no se pudo reconstruir (A, Σ e intercepto no se reportan). Se fija
  uno documentado (A del ejemplo, c = (2.5, −0.5), C = (1, −0.6), Σ = [[1, .3], [.3, .5]], semilla 26) y se
  reportan sus cifras: radio 0.6002, coeficientes externos 0.9204 y −0.5905, MAE VAR 1.245/1.117 y
  VARX 0.885/0.858 (el original: 0.5448; 1.0171 y −0.5826; 1.244/1.177 y 0.981/0.635). La conclusión no cambia.
- Cap. 27: persistencia 0.9466 (0.1439 + 0.8027); el original decía 0.9467.
- El proyecto del cap. 24 pasa a llamarse "Proyecto de la Unidad II"; el integrador de la Parte IV queda en el 27.
- Ejemplos a mano y autocontroles verificados: todos correctos. Cap. 28, ejercicio 1 usa los datos del
  original, y = (3, 5, 7).
- Bibliografía: Benjamini y Hochberg (1995), Bollerslev (1986), Engle (1982), Lütkepohl (2005), Newey y West
  (1987), Sims (1980), Wasserstein y Lazar (2016), White (1980).
- Pendiente: caps. 31–48 de la v0.9 del autor; diapositivas de los caps. 19 en adelante.

## v0.8 — 19 dic 2026
Se integra la Parte IV (caps. 19–24: AR, MA, ARMA, ARIMA, Box–Jenkins y SARIMA) desde la v0.8 del autor
(259 pp., caps. 1–42; caps. 1–30 idénticos a su v0.6; nuevos 31–42).
- Módulo único `codigo/parte4/modelos_arima.py` (CSS con filtro lfilter, pronóstico recursivo, integración
  ordinaria y estacional, Ljung–Box) y `codigo/parte4/generar_figuras.py` (6 figuras).
- Los laboratorios reproducen **exactamente** las cifras del autor (semillas 19–24): AR(2), MA(1), ARMA(1,1),
  ARIMA(1,1,1), tabla de candidatos de Box–Jenkins y SARIMA (validación y prueba).
- Se agregan comparaciones con referencias que el original no reportaba: AR(2) MAE 0.670 vs ingenuo 0.870;
  MA(1) 0.856 vs media 0.797; ARMA(1,1) 1.364 vs ingenuo 1.966; ARIMA 8.446 vs ingenuo 5.947 y deriva 10.412
  (se explica por qué la persistencia gana en ese origen).
- Ejemplos a mano y autocontroles verificados: todos correctos.
- Bibliografía: Akaike (1974), Brockwell y Davis (2016), Hannan y Rissanen (1982), Hyndman y Khandakar (2008),
  Schwarz (1978).
- Pendiente: caps. 25–30 (Parte IV restante y Parte V) y caps. 31–42 de la v0.8 del autor.

## v0.7 — 19 dic 2026
Se integra la Parte III (caps. 13–18) desde la v0.6 del autor (196 pp., caps. 1–30; caps. 1–24 idénticos a su v0.5).
- Todos los métodos de la Parte III en un solo módulo: `codigo/parte3/metodos_clasicos.py` (protocolo común, semilla 13)
  y `codigo/parte3/generar_figuras.py`.
- Ejemplos a mano y autocontroles verificados: todos correctos. Corrección: en el cap. 14 el original decía "s = 0.9";
  lo correcto es s² = 0.9 (el error estándar predictivo 1.5 y el intervalo (12.05, 24.95) sí eran correctos).
- La semilla del autor no estaba disponible: la tabla comparativa (cap. 18) y los MAE citados en los caps. 13–17 son los
  que produce el módulo. Los hiperparámetros elegidos coinciden con los del autor (SMA w = 12, EMA 0.2, Holt (0.2, 0.1, 1)
  y (0.8, 0.6, 0.9), HW (0.2, 0.1, 0.6)) salvo SES, que aquí elige α = 1 (= ingenuo); se reescribió esa interpretación.
  Con estos datos gana la regresión armónica (MAE 2.151), seguida de HW aditivo (2.252).
- Bibliografía: Gardner (1985), Holt (2004), Hyndman et al. (2002), Winters (1960).
- Pendiente: Parte IV (caps. 19–24) y caps. 25–30 de la v0.6 del autor.

## v0.6 — 19 dic 2026
Se integra la Parte II (caps. 7–12) de la v0.5 del autor (159 pp., caps. 1–24), reconstruida desde el PDF (sin fuente LaTeX).
- Caps. 1–6 de la v0.5 del autor son idénticos a los de su v0.2: no hubo cambios que integrar.
- Texto del autor conservado y adaptado al diseño; notación ln, B; etiquetas del temario:
  cap. 7 → 1.1/1.1.2; cap. 8 → 1.1.2 y anticipo 3.1; cap. 9 → 1.2.1/1.2.2 (preparación); cap. 10 → 1.1.4;
  cap. 11 → 1.2, 1.2.1–1.2.4; cap. 12 → 1.1.3, 1.1.5, 1.2.4 y anticipo 2.1.
- Agregado para cubrir el programa (1.2.2 y 1.2.4): sección "Rupturas en la media y homocedasticidad" en el cap. 11
  (prueba de Chow con ejemplo a mano, Goldfeld–Quandt, ejercicio 11.7) y párrafo sobre por qué importa la estacionariedad (1.2.3).
- Verificación con código (`codigo/cap07`–`cap12`): todos los ejemplos y autocontroles coinciden, salvo:
  * cap. 12, PACF de orden 2 del MA(1) con θ = 0.7: el valor correcto es −0.2832 (el original decía −0.2834).
  * cap. 11, tabla Monte Carlo: los valores críticos (−2.934, 0.446, −2.967) se reproducen exactamente, pero las trayectorias
    evaluadas y el crítico KPSS del AR(0.6) no (el script completo del autor no estaba disponible). Se reportan los resultados
    reales de `cap11_ejemplos.py` (críticos KPSS AR 0.63; AR y caminata con lecturas concordantes) y se reescribió la interpretación.
  * cap. 12, Ljung–Box simulado: se reportan los valores reales del script (Q = 538.46 y 11.41).
- Figuras nuevas con la paleta del libro (`codigo/capNN/generar_figuras.py`).
- Bibliografía: Box y Cox (1964), Cleveland et al. (1990), Dickey y Fuller (1979), KPSS (1992), Ljung y Box (1978), Phillips y Perron (1988).
- Pendiente: Parte III (caps. 13–18) y Parte IV (caps. 19–24) de la v0.5 del autor.

## v0.5 — 18 dic 2026
Se integran los capítulos 2–6 de la v0.2 del autor (Parte I completa) al proyecto LaTeX.
- Texto del autor conservado; se adaptó al diseño (definiciones, ejemplos resueltos, ¡Cuidado!, resumen) y a la notación del libro
  (ln en lugar de log; B como operador de rezago con L como alternativa).
- Etiquetas del temario ESCOM: cap. 3 → 1.1.2 (y anticipos 1.1.4, 1.2.3, 2.1.1); cap. 4 → 1.1.3; cap. 5 → apoyo a 1.1; cap. 6 → 1.1.1.
- Todos los cálculos de los ejemplos y autocontroles se verificaron con código (`codigo/capNN/capNN_ejemplos.py`); las salidas del libro son las reales.
- Figuras regeneradas con la paleta del libro (`codigo/capNN/generar_figuras.py`, estilo común en `codigo/estilo_figuras.py`);
  las etiquetas de la figura de pronóstico pasan del inglés al español.
- Bibliografía: se agregan Hunter (2007) y McKinney (2010).
- El cap. 1 de la v0.2 del autor es igual al de la v0.1; se conserva el cap. 1 fusionado de la v0.4.

## v0.4 — 18 dic 2026
Temario oficial de la UA (lámina 9 de las diapositivas) integrado al cuerpo del libro.
- Índice maestro detallado: bajo cada uno de los 67 capítulos se listan sus temas previstos; los 30 contenidos del programa
  (1.1 a 3.4.3) aparecen con su numeración y redacción originales y la etiqueta \prog{x.y.z}. Cada contenido está asignado
  a un solo capítulo principal (verificado por `codigo/generar_indice_maestro.py`).
- Guía de la UA: tabla con horas T / P / AA por tema (totales 54 / 27 / 24; 3.2 y 3.3 comparten 3.0 / 1.5 / 3.0).
- Cap. 1: etiquetas "Temario ESCOM" al inicio de las secciones que trabajan 1.1, 1.1.1, 1.1.2 y 1.1.4.
- Para regenerar el índice maestro: `python codigo/generar_indice_maestro.py` (escribe frontmatter/plan_de_la_obra.tex).

## v0.3 — 18 dic 2026
Se incorporan las diapositivas del curso "Análisis de series de tiempo" (ESCOM, 24-25/2, 521 láminas) y el programa oficial de la UA.
- Nueva sección `frontmatter/programa_escom.tex`: datos generales de la UA (Lic. en Ciencia de Datos, VI semestre; 54 h T + 27 h P + 24 h AA),
  tabla de correspondencia subtema → capítulo para las tres unidades, ruta semanal por unidad, prácticas (P1, P3, P4 del curso; P2, P5–P8 propuestas),
  esquema de evaluación del autor y evaluación diagnóstica.
- Títulos ampliados (misma numeración) para cubrir el programa: cap. 11 (+ pruebas de ruptura), cap. 25 (+ regresión con retraso),
  cap. 38 (+ espectros cruzados), cap. 40 (+ extracción de señales).
- Se retira la "ruta sugerida" anterior del índice maestro (la sustituye la guía).
- Cap. 1: recuadro de correspondencia con el programa; definiciones económica/matemática y ejemplos (ventas, bolsa, señales del cuerpo, sismos);
  estrategia Box–Jenkins (1970) con diagrama; enfoques descriptivo/inferencial y pasado/presente/futuro; componentes sistemáticos (nivel, tendencia,
  estacionalidad) y no sistemático; tabla de nueve tipos de series; diagrama de las 5 etapas del análisis y las 5 decisiones de recolección
  (faltantes, espaciamiento, extremos, horizonte, partición).
- Material de las diapositivas para capítulos futuros: pruebas DF/ADF/PP/KPSS (lám. 114–135), prácticas 3 y 4 (136–160), operador diferencial
  y ecuaciones en diferencia (97–113, 197–), AR/MA/ARIMA/ARMAX (174–300), ACF/PACF y homocedasticidad (333–365), periodicidad y FFT (420–449),
  filtros espectrales paramétricos (450–492), Wiener/Kalman/HP (493–520).

## v0.2 — 18 dic 2026
Fusión de dos versiones:
- **v0.1 del autor** (índice maestro de 67 capítulos en 10 partes; cap. 1 "Introducción e historia").
- **Borrador de diseño** (28 capítulos; estilo LaTeX con recuadros, datos simulados de la CDMX, figuras y código).

Decisiones:
- Se adopta el **índice maestro de 67 capítulos** de la v0.1 (numeración estable).
- Se adopta el **diseño LaTeX** del borrador (estilo `estilo/seriesdetiempo.sty`).
- El **cap. 1** combina ambos: historia, notación, contrato de datos, pronóstico, MAE/RMSE/MASE,
  errores frecuentes, preguntas y rúbrica (v0.1) + componentes aditivo/multiplicativo,
  ejemplos de inflación y caminata aleatoria, contexto México, datos simulados y laboratorio (borrador).
- La serie mensual del laboratorio (semilla 42) es la misma de la figura de componentes.
- Licencias: se definirán antes de la publicación (texto de la v0.1).

Material retirado del cap. 1 y guardado para capítulos posteriores
(`capitulos/reservado/material_cap01_v01.tex`, no se compila):
- Momentos de un proceso → caps. 3 y 11.
- Autocorrelación muestral calculada a mano (serie de 10 trimestres, r1 = 0.598, r2 = 0.438) y medias móviles → caps. 12 y 15.
  La figura correspondiente se regenera con `fig_ejemplo_mano()` en `codigo/cap01/generar_figuras.py`.
- Operadores de rezago L, diferencia ∇ y diferencia estacional ∇s, con ejemplo a mano → caps. 2 y 19–22.
- Ejercicios de ACF a mano, desarrollo de polinomios en L, tendencia lineal diferenciada y MA(1).

## v0.1 — dic 2026
Versión del autor: índice maestro y cap. 1.

# Genera frontmatter/plan_de_la_obra.tex con el temario ESCOM integrado.
# Secciones entre [[x.y.z|texto]] son contenidos del programa oficial.
import re
P = [
("I","Fundamentos de las series de tiempo",[
 ("Introducción e historia de las series de tiempo","[[1.1|Naturaleza de series de tiempo]]; una pregunta antes de un modelo; breve historia y metodología Box--Jenkins; definición y notación; tipos de series y calidad temporal; componentes e interpretación; rezagos y diferencias; procesos estocásticos y estacionariedad (introducción); de la descripción al pronóstico; laboratorio; flujo de trabajo reproducible"),
 ("Fundamentos matemáticos","sumatorias y series; ecuaciones en diferencia de primer y segundo orden; operadores de rezago $B$ y de diferencia $\\nabla$; polinomios de retraso y sus raíces; números complejos y funciones trigonométricas; álgebra matricial básica"),
 ("Probabilidad y procesos estocásticos","variables aleatorias y momentos; distribuciones conjuntas y condicionales; [[1.1.2|Modelos estadísticos de series de tiempo]]; proceso estocástico, realización y ergodicidad; estacionariedad estricta y débil; procesos gaussianos"),
 ("Estadística descriptiva temporal","medidas de posición y dispersión por ventana; [[1.1.3|Medidas de dependencia]]: covarianza y correlación entre periodos; tasas de crecimiento; estadísticos por periodo estacional; enfoque descriptivo e inferencial"),
 ("Manipulación de datos temporales con Python","fechas e índices en \\texttt{pandas}; frecuencias y remuestreo; espaciamiento uniforme; datos faltantes e imputación; valores extremos; zonas horarias; fuentes abiertas de México (INEGI, Banxico, SIMAT, CDMX)"),
 ("Visualización de series de tiempo","[[1.1.1|Visualización gráfica de una serie de tiempo]]; gráficas estacionales y de subseries; diagramas de rezagos; mapas de calor calendario; buenas prácticas"),
]),
("II","Análisis y transformación de series temporales",[
 ("Componentes de una serie de tiempo","nivel, tendencia, estacionalidad y ruido; descomposición clásica aditiva y multiplicativa; índices estacionales; STL y MSTL; desestacionalización"),
 ("Tendencia, ciclos y estacionalidad","tendencias deterministas; ciclos y estacionalidades múltiples; regresores de Fourier; introducción al comportamiento cíclico y la periodicidad (ver cap.~35)"),
 ("Transformaciones y normalización","logaritmos y Box--Cox; diferenciación regular y estacional; escalamiento y normalización sin fuga de información"),
 ("Ruido blanco y caminata aleatoria","[[1.1.4|Series de tiempo estacionarias]]; ruido blanco; caminata aleatoria con y sin deriva; tendencia determinista frente a estocástica; retornos"),
 ("Estacionariedad, raíces unitarias y pruebas de ruptura","[[1.2|Estacionariedad y sus pruebas estadísticas]]; [[1.2.1|Alcances de las pruebas estadísticas y estacionariedad como propiedad de escala]]; [[1.2.2|Estacionariedad de la media, homocedasticidad y estacionariedad en sentido amplio]]; [[1.2.3|Estacionariedad en sentido amplio: razones de su existencia e implicaciones]]; [[1.2.4|Pruebas de tendencia y ruptura en la media y para homocedasticidad y función de autocorrelación estacionaria]]; pruebas Dickey--Fuller, ADF, Phillips--Perron y KPSS; pruebas de Chow y CUSUM"),
 ("Autocovarianza, ACF y PACF","[[1.1.5|Estimación de correlación]]; autocovarianza y autocorrelación muestrales; bandas de significancia; prueba de Ljung--Box; PACF, ecuaciones de Yule--Walker y algoritmo de Durbin--Levinson; lectura de correlogramas"),
]),
("III","Métodos clásicos de pronóstico",[
 ("Métodos ingenuos de referencia","ingenuo, ingenuo estacional, media y deriva; origen y horizonte; por qué toda comparación empieza aquí"),
 ("Regresión lineal temporal","tendencia y variables indicadoras estacionales; errores autocorrelacionados; regresión espuria; Durbin--Watson; práctica de regresión lineal en contexto de series de tiempo"),
 ("Promedios móviles SMA y EMA","promedios móviles simples, centrados y ponderados; promedio móvil exponencial; práctica de suavizamiento de series de tiempo"),
 ("Suavizamiento exponencial simple","modelo, parámetro de suavizamiento y valor inicial; elección por error cuadrático; marco ETS"),
 ("Método de Holt","nivel y tendencia; tendencia amortiguada; intervalos de predicción"),
 ("Método de Holt-Winters","estacionalidad aditiva y multiplicativa; selección entre los nueve tipos de series; evaluación"),
]),
("IV","Modelos estadísticos",[
 ("Modelos autorregresivos AR","[[2.1|Tipos de series de tiempo y su parametrización]]; [[2.1.1|Procesos autorregresivos]]: AR(1), AR(2) y AR($p$); condiciones de estacionariedad; ACF y PACF teóricas"),
 ("Modelos de medias móviles MA","[[2.1.2|Procesos de promedio móvil]]: MA(1), MA(2) y MA($q$); invertibilidad; representaciones AR($\\infty$) y MA($\\infty$)"),
 ("Modelos ARMA","[[2.1.3|Procesos de media móvil autorregresiva (ARMA)]]; [[2.1.4|Estimación de parámetros en modelos ARMA]]; [[2.2|Pronósticos con modelos ARMA]]; varianza del error de pronóstico"),
 ("Modelos ARIMA","[[2.4|Evaluación de órdenes de integración: procesos ARIMA]]; diferenciación e integración; constante y deriva; pronóstico"),
 ("Metodología Box-Jenkins","identificación, estimación, validación y uso; búsqueda automática de órdenes; caso guiado"),
 ("Modelos SARIMA","diferencia estacional; modelos multiplicativos; identificación estacional; afluencia del Metro"),
 ("Modelos ARMAX, ARIMAX, SARIMAX y regresión con retraso","[[2.3|Procesos dependientes de variables externas (ARMAX)]]; función de transferencia y coeficientes de respuesta al impulso; [[3.4.2|Modelos de regresión con retraso]]; regresión con errores ARIMA; SARIMAX"),
 ("Modelos multivariados VAR y VARX","especificación y orden; causalidad de Granger; impulso-respuesta; descomposición de varianza"),
 ("Modelos ARCH y GARCH","hechos estilizados de rendimientos; ARCH($q$) y GARCH($p,q$); extensiones; tipo de cambio peso--dólar"),
]),
("V","Estimación y diagnóstico estadístico",[
 ("Método de mínimos cuadrados","mínimos cuadrados ordinarios y condicionales; propiedades; aplicación a modelos AR"),
 ("Método de máxima verosimilitud","verosimilitud exacta y condicional de modelos ARMA; optimización numérica; errores estándar"),
 ("Inferencia estadística y p-valores","pruebas de hipótesis; errores tipo I y II; p-valores y su interpretación; alcance de las pruebas en series dependientes"),
 ("Análisis de residuos","residuos frente a errores; normalidad; autocorrelación residual y Ljung--Box"),
 ("Homocedasticidad y heterocedasticidad","diagnóstico gráfico; pruebas de Breusch--Pagan, White y ARCH-LM; transformaciones estabilizadoras"),
 ("Criterios de información AIC y BIC","AIC, AICc y BIC; selección de órdenes; parsimonia"),
 ("Métricas de error y validación temporal","MAE, RMSE, MAPE y MASE; validación con origen móvil; prueba de Diebold--Mariano; pronóstico probabilístico"),
]),
("VI","Procesamiento digital de señales temporales",[
 ("Introducción al procesamiento de señales","[[3.1|Comportamiento cíclico y periodicidad]]; señales y sistemas; muestreo y \\emph{aliasing}; [[3.4|Filtrado]]; [[3.4.1|Filtros lineales]]: convolución, filtros FIR e IIR"),
 ("Transformada de Fourier","series de Fourier; [[3.1.2|Periodograma y transformada de Fourier discreta]]; FFT; resolución en frecuencia"),
 ("Transformada Z","definición y propiedades; función de transferencia; polos, ceros y estabilidad; relación con los polinomios de retraso"),
 ("Densidad espectral de potencia y espectros cruzados","[[3.1.1|Densidad espectral]]; [[3.2|Estimación espectral]]; [[3.2.2|No paramétrica]]: periodograma suavizado, ventanas, Bartlett y Welch; [[3.3|Series múltiples y espectros cruzados]]: coespectro, coherencia y fase"),
 ("Filtros espectrales paramétricos","[[3.2.1|Paramétrica]]: espectro de modelos AR y ARMA; métodos de Yule--Walker y Burg; elección del orden"),
 ("Filtro de Wiener y extracción de señales","[[3.4.3|Extracción de señales y filtro óptimo]]; criterios de óptimo (MSE, SNR); filtro de Wiener; suavizamiento"),
 ("Filtro de Kalman","modelos de espacio de estados; predicción y actualización; suavizador; estimación de variables no observables"),
 ("Filtro Hodrick-Prescott","separación de tendencia y ciclo; elección de $\\lambda$; limitaciones en los extremos"),
 ("Transformada Wavelet","análisis tiempo-frecuencia; transformadas continua y discreta; eliminación de ruido"),
]),
("VII","Machine Learning para series de tiempo",[
 ("Ingeniería de características temporales","rezagos, ventanas y calendario; estrategias recursiva y directa; fuga de información"),
 ("Regresión y máquinas de soporte vectorial","regresión regularizada; SVR; validación temporal"),
 ("Random Forest","árboles de regresión; bosques aleatorios; importancia de variables"),
 ("XGBoost y LightGBM","\\emph{gradient boosting}; ajuste de hiperparámetros con validación temporal"),
 ("Prophet y modelos aditivos","tendencia por tramos; estacionalidades de Fourier; días festivos de México"),
 ("Clustering de series de tiempo y DTW","distancias entre series; \\emph{dynamic time warping}; agrupamiento"),
 ("Detección de anomalías","anomalías puntuales y contextuales; métodos estadísticos y basados en pronóstico; afluencia del Metro"),
]),
("VIII","Deep Learning para series de tiempo",[
 ("Redes neuronales artificiales","perceptrón multicapa para series; entrenamiento; regularización"),
 ("Redes neuronales recurrentes RNN","recurrencia; retropropagación en el tiempo; gradiente evanescente"),
 ("Redes LSTM","compuertas y memoria; arquitecturas codificador-decodificador"),
 ("Redes GRU","compuertas simplificadas; comparación con LSTM"),
 ("Redes convolucionales temporales","convoluciones causales y dilatadas; TCN"),
 ("Mecanismos de atención y Transformers","atención; \\emph{transformers} para series; N-BEATS y N-HiTS"),
 ("Modelos fundacionales de series temporales","modelos preentrenados; pronóstico sin entrenamiento; criterios de uso"),
]),
("IX","Temas avanzados",[
 ("Generación de series temporales sintéticas","simulación de procesos; aumento de datos; modelos generativos"),
 ("Pronóstico probabilístico e incertidumbre","intervalos de predicción; cuantiles; calibración"),
 ("Series de tiempo espaciotemporales","matrices de pesos espaciales; índice de Moran; modelos STARIMA"),
 ("Series de tiempo y Big Data","procesamiento distribuido; flujos en tiempo real"),
 ("Despliegue de modelos de pronóstico","reentrenamiento; monitoreo; reproducibilidad"),
]),
("X","Proyectos integradores",[
 ("Pronóstico de afluencia del Metro","proyecto final \\emph{Ciudades inteligentes}"),
 ("Modelado epidemiológico SEIRD","modelos compartimentales y series de casos"),
 ("Pronóstico de pacientes con COVID-19","series por municipio; retrasos de notificación"),
 ("Análisis de contaminación atmosférica","SIMAT; estacionalidad diaria y anual; espectro"),
 ("Análisis de series financieras","retornos, volatilidad y tipo de cambio"),
]),
]
def fmt(t):
    return re.sub(r"\[\[([\d.]+)\|([^\]]+)\]\]", lambda m: "\\prog{%s}\\,\\textbf{%s}"%(m.group(1),m.group(2)), t)
out=[r"""\chapter*{Índice maestro de la obra}
\addcontentsline{toc}{chapter}{Índice maestro de la obra}
\markboth{Índice maestro de la obra}{Índice maestro de la obra}

\newcommand{\partepl}[2]{\par\medskip\noindent{\sffamily\bfseries\color{azulosc}Parte #1.\ #2}\par\nopagebreak\vspace{-3pt}\noindent{\color{azul}\rule{\linewidth}{0.6pt}}\par\nopagebreak}
\newcommand{\cappl}[3]{\par\smallskip\noindent\hangindent=2.4em\hangafter=1\makebox[1.8em][r]{\sffamily\bfseries\color{azul}#1}\hspace{0.6em}{\sffamily\bfseries #2}#3\par\nopagebreak}
\newcommand{\secpl}[1]{{\small\par\raggedright\leftskip=2.4em\noindent #1\par}}
\newcommand{\incluido}{\ \textsf{\footnotesize\color{aqua!70!black}(desarrollado en esta versión)}}

\noindent Los capítulos 1 a 30 (Partes~I a~IV y el inicio de la Parte~V) están desarrollados; los demás títulos corresponden al
plan editorial completo. La numeración es estable y los capítulos pendientes
no reciben páginas ficticias. Bajo cada título se listan los temas previstos.

\begin{nota}
\textbf{Temario oficial integrado.} Los contenidos marcados con una etiqueta,
como \prog{1.2.4}, son los del programa de estudios de la unidad de
aprendizaje \emph{Análisis de Series de Tiempo} de la Licenciatura en Ciencia
de Datos (ESCOM-IPN), con su numeración y redacción originales. Los tres
temarios quedan cubiertos así: Unidad~I en los capítulos 1--12, Unidad~II en
los capítulos 19--25 y Unidad~III en los capítulos 25 y 35--41. La guía que
sigue a este índice resume las horas y la ruta semanal.
\end{nota}
"""]
n=0
for num,nom,caps in P:
    out.append(f"\\partepl{{{num}}}{{{nom}}}\n")
    for t,secs in caps:
        n+=1
        out.append(f"\\cappl{{{n}}}{{{t}}}{{{'\\incluido' if n<=30 else ''}}}\n\\secpl{{{fmt(secs)}.}}\n")
assert n==67
open(__import__('pathlib').Path(__file__).resolve().parents[1]/'frontmatter'/'plan_de_la_obra.tex','w',encoding='utf-8').write("".join(out))
# coverage check
codes=re.findall(r"\[\[([\d.]+)\|",str(P))
need="1.1 1.1.1 1.1.2 1.1.3 1.1.4 1.1.5 1.2 1.2.1 1.2.2 1.2.3 1.2.4 2.1 2.1.1 2.1.2 2.1.3 2.1.4 2.2 2.3 2.4 3.1 3.1.1 3.1.2 3.2 3.2.1 3.2.2 3.3 3.4 3.4.1 3.4.2 3.4.3".split()
print("faltan:",[c for c in need if c not in codes], "dup:",[c for c in set(codes) if codes.count(c)>1])

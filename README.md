# Series de Tiempo con Python

**Diapositivas por capítulo (1–18, con el diálogo del profesor en las notas):** [`diapositivas/pptx/`](diapositivas/pptx/)

**PDF más reciente:** [`pdf/Series_de_Tiempo_con_Python_v0.25.pdf`](pdf/Series_de_Tiempo_con_Python_v0.25.pdf)

*Fundamentos matemáticos, modelos estadísticos, inteligencia artificial y aplicaciones reales* — Colección Ciencia de Datos
Daniel Jiménez Alcantar

Versión 0.25 (manuscrito completo en revisión): índice maestro de 67 capítulos en 10 partes, guía de correspondencia con el programa ESCOM-IPN, las diez partes completas (capítulos 1–67) y solucionarios de todos los capítulos (apéndices A–J). Ver `BITACORA.md`.

## Estructura

```
main.tex                 Documento principal (descomenta los \include conforme avances)
estilo/                  Paquete de estilo (cajas, código, colores, encabezados)
frontmatter/             Portada, prefacio e índice maestro
capitulos/reservado/     Material escrito que se usará en capítulos posteriores (no se compila)
capitulos/               Un archivo .tex por capítulo
backmatter/              Bibliografía
figuras/capNN/           Figuras generadas por los scripts
codigo/capNN/            Código Python de cada capítulo
codigo/soluciones/       Ejercicios de programación de los solucionarios (capítulos 1–67)
datos/                   Conjuntos de datos (los *_simulado* son didácticos, no oficiales)
```

## Reproducir datos y figuras

```bash
pip install -r requirements.txt
cd codigo/cap01 && python generar_datos.py && python generar_figuras.py && cd ..
for c in cap02 cap03 cap04 cap05 cap06 cap07 cap08 cap09 cap10 cap11 cap12 parte3 parte4 parte5 parte6 parte7 parte8; do (cd $c && python generar_figuras.py); done
python parte3/metodos_clasicos.py   # tabla comparativa de la Parte III
python parte4/modelos_arima.py      # resultados de los capítulos 19–24
python parte5/modelos_estimacion.py # resultados de los capítulos 25–34
python parte6/procesamiento_senales.py # resultados de los capítulos 35–43
python parte7/aprendizaje_automatico.py # resultados de los capítulos 44–50
python parte8/redes_numpy.py           # capítulos 51–54: MLP, RNN, LSTM y GRU en NumPy
python parte8/modelos_avanzados.py     # capítulos 55–57: CNN causal, atención y transferencia
python parte9/temas_avanzados.py       # capítulos 58–62: sintéticos, intervalos, STAR, bloques y servicio
python parte9/temas_avanzados.py --serve  # servicio local de demostración (127.0.0.1:8765)
python parte10/proyectos.py            # capítulos 63–67: Metro, SEIRD, nowcast, contaminación y volatilidad
python cap04/cap04_ejemplos.py   # cada capítulo tiene su capNN_ejemplos.py
```

## Compilar el libro

```bash
latexmk -pdf main.tex
```
Requiere TeX Live con `babel-spanish` (paquete `texlive-lang-spanish` en Debian/Ubuntu).

## Licencia

Por definir antes de la publicación.

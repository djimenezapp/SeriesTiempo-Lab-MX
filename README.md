# Series de Tiempo con Python

**Diapositivas por capítulo (1–18, con el diálogo del profesor en las notas):** [`diapositivas/pptx/`](diapositivas/pptx/)

**PDF más reciente:** [`pdf/Series_de_Tiempo_con_Python_v0.9.pdf`](pdf/Series_de_Tiempo_con_Python_v0.9.pdf)

*Fundamentos matemáticos, modelos estadísticos, inteligencia artificial y aplicaciones reales* — Colección Ciencia de Datos
Daniel Jiménez Alcantar

Versión 0.9 (manuscrito en desarrollo): índice maestro de 67 capítulos en 10 partes, guía de correspondencia con el programa ESCOM-IPN y Partes I a IV completas y capítulos 28–30 de la Parte V (capítulos 1–30). Ver `BITACORA.md`.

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
datos/                   Conjuntos de datos (los *_simulado* son didácticos, no oficiales)
```

## Reproducir datos y figuras

```bash
pip install -r requirements.txt
cd codigo/cap01 && python generar_datos.py && python generar_figuras.py && cd ..
for c in cap02 cap03 cap04 cap05 cap06 cap07 cap08 cap09 cap10 cap11 cap12 parte3 parte4 parte5; do (cd $c && python generar_figuras.py); done
python parte3/metodos_clasicos.py   # tabla comparativa de la Parte III
python parte4/modelos_arima.py      # resultados de los capítulos 19–24
python parte5/modelos_estimacion.py # resultados de los capítulos 25–30
python cap04/cap04_ejemplos.py   # cada capítulo tiene su capNN_ejemplos.py
```

## Compilar el libro

```bash
latexmk -pdf main.tex
```
Requiere TeX Live con `babel-spanish` (paquete `texlive-lang-spanish` en Debian/Ubuntu).

## Licencia

Por definir antes de la publicación.

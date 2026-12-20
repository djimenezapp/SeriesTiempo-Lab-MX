# Diapositivas por capítulo

Presentaciones en PowerPoint (16:9) para impartir el curso **Análisis de Series de Tiempo (ESCOM-IPN)** con el libro *Series de Tiempo con Python*. Hay una presentación por capítulo (1 a 27) en `pptx/`.

Cada presentación incluye:

- portada, objetivos de la sesión y etiquetas del temario ESCOM;
- definiciones, fórmulas (renderizadas con LaTeX), ejemplos resueltos paso a paso, figuras del libro, código y salidas reales;
- preguntas para el grupo, actividades, errores frecuentes, ejercicios e ideas clave;
- **el diálogo del profesor en las notas del orador** de cada diapositiva: minutos de inicio y fin, lo que se dice (`PROFESOR:`), preguntas al grupo con sus respuestas esperadas, actividades y la transición a la siguiente diapositiva. En la diapositiva de ejercicios, las notas traen las respuestas.

## Cómo editar y regenerar

El contenido de cada capítulo está en `contenido/capNN.yaml` (texto de las diapositivas, fórmulas en LaTeX y diálogo). Para regenerar:

```bash
pip install pyyaml pillow          # además: LaTeX (pdflatex) y poppler (pdftocairo)
npm install
python3 preparar.py 13             # fórmulas y figuras → build/cap13.json
node deck.js 13                    # → pptx/Cap13_Metodos_ingenuos.pptx
npm run todo                       # todos los capítulos con contenido
```

Tipos de diapositiva disponibles en el YAML: `portada`, `objetivos`, `seccion`, `texto`, `tarjetas`, `def`, `eq`, `ejemplo`, `tabla`, `figura`, `codigo`, `cuidado`, `pregunta`, `ejercicios` y `cierre`. Cada una lleva `min` (minutos) y `d` (diálogo).

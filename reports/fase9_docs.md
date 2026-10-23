# Informe de Fase 9: Documentación y Notebooks (`reports/fase9_docs.md`)

## 1. Archivos Actualizados

- **`README.md`**:
  - Actualizado al periodo **2015–2025** (con calentamiento de indicadores y FFD en 2014, y activo único `QQQ`).
  - Runbook completo en orden de ejecución (sonda AV News, precios QQQ AV, validación contra Databento, universo SEC+AV, FNSPID, AV News, NYT, FOMC, calendario de eventos FRED/SEC, corpus unificado + solape, alineación D7, embeddings FinBERT `max_tokens=64`, entrenamiento walk-forward 5 pliegues) con tiempos estimados y presupuesto de llamadas a Alpha Vantage (~2 llamadas sonda + ~289 llamadas precios QQQ + ~82 llamadas precios candidatos $U$ + ~3 000–8 000 llamadas `NEWS_SENTIMENT`).
  - Documentación resumida de la regla causal `D7`, los $S = 4$ segmentos (`company_in`, `company_off`, `macro_in`, `macro_off`) y la ponderación por `entity_weight`.
- **`docs/superpowers/specs/2026-09-13-qqq-hybrid-multimodal-design.md`**:
  - Añadida nota de actualización en el encabezado que remite a `docs/superpowers/specs/2026-10-23-alpha-vantage-qqq-y-noticias.md` para la arquitectura de datos, universo, corpus multi-fuente, regla `D7`, $S = 4$ segmentos y periodo 2015–2025.
- **`notebooks/build_notebooks.py`, `notebooks/exploration.ipynb`, `notebooks/validation.ipynb`**:
  - Añadida sección en `exploration.ipynb` para auditar la cobertura de artículos por fuente (`source`), categoría (`category`) y año (`by_source_year`, `by_category_year`), además de la visualización de `entity_weight` y los 4 segmentos.
  - Regenerados ambos `.ipynb` con `nbformat` y validados contra `tests/test_notebooks.py`.


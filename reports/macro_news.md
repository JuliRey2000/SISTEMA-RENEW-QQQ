# Informe de Fase 5: Noticias Macro (NYT Archive + FOMC)

Fecha: 2026-10-23

## 1. NYT Archive API (`src/data/nyt.py`)

> **Estado de ejecución:**
> `NYT_API_KEY` aún no está definida en `.env`. Al añadir `NYT_API_KEY` en `.env`, ejecutar:
> ```bash
> python -m src.data.nyt --config configs/default.yaml
> ```
> Esto descargará de forma idempotente los 133 meses (`2014-12` a `2025-12`) en `data/raw/nyt/YYYY-MM.json` respetando códigos HTTP 429 y filtrará los artículos macroeconómicos.

### Reglas de filtrado y marcas horarias (`time_known`) verificadas por TDD (`tests/test_nyt_fomc.py`):
- **Filtro editorial y temático**:
  1. `news_desk` o `section_name` pertenece a `news.nyt.news_desks` (`Business`, `BusinessDay`, `Business Day`, `Financial`, `Economy`, `DealBook`, `Technology`, `Washington`, `Politics`), **y**
  2. Pertenece a un desk económico puro (`Business`, `BusinessDay`, `Business Day`, `Financial`, `Economy`, `DealBook`) **o** el titular (`headline.main`) / resumen (`abstract`) contiene alguna de las 20 `macro_keywords` sin distinguir mayúsculas.
- **Detección de hora desconocida (`time_known = 0`)**:
  - Se marca `time_known = 0` si el timestamp cae exactamente a medianoche en Nueva York (`00:00:00 ET`), a medianoche UTC (`00:00:00 UTC`), o si una marca `HH:MM:SS` se repite de forma anómala (`> 10 %` de los artículos del mes con al menos 5 ocurrencias en lotes de `>= 20` artículos).

---

## 2. Documentos del FOMC por año (`2014-12` a `2025-12`)

Calendario histórico completo (`src/data/fomc.py`): **180 documentos** en total (**91 comunicados de decisión** + **89 actas**), todos con `time_known = 1`, `source = "fomc"` y `category = "macro"`.

| Año | `FOMC_DECISION` (Comunicados) | `FOMC_MINUTES` (Actas publicadas ese año) | Total documentos FOMC | Notas |
|---|---|---|---|---|
| 2014 (dic) | 1 | 0 | **1** | Calentamiento dic 2014 (acta publicada en ene 2015) |
| 2015 | 8 | 8 | **16** | 8 reuniones ordinarias |
| 2016 | 8 | 8 | **16** | 8 reuniones ordinarias |
| 2017 | 8 | 8 | **16** | 8 reuniones ordinarias |
| 2018 | 8 | 8 | **16** | 8 reuniones ordinarias |
| 2019 | 8 | 8 | **16** | 8 reuniones ordinarias |
| 2020 | 10 | 8 | **18** | 7 ordinarias + 3 decisiones extraordinarias COVID-19 (3, 15 y 23 mar) |
| 2021 | 8 | 8 | **16** | 8 reuniones ordinarias |
| 2022 | 8 | 8 | **16** | 8 reuniones ordinarias |
| 2023 | 8 | 8 | **16** | 8 reuniones ordinarias |
| 2024 | 8 | 8 | **16** | 8 reuniones ordinarias |
| 2025 | 8 | 9 | **17** | 8 ordinarias + acta de dic 2024 (ene 2025) y dic 2025 (30 dic 2025) |
| **Total** | **91** | **89** | **180** | |


# Informe de Fase 4: Alpha Vantage `NEWS_SENTIMENT`

Fecha: 2026-10-23

## Origen de las cifras (Reales vs Fixtures / Pendientes de Alpha Vantage)

- **PENDIENTE — Descarga de `NEWS_SENTIMENT` (`data/raw/av_news/`, `data/processed/news_av.parquet`)**: `ALPHAVANTAGE_API_KEY` aún no está activa en `.env`. **No se afirma ningún conteo de llamadas, artículos por mes/ticker ni cobertura real de Alpha Vantage hasta realizar la descarga.**
- **Ejemplo ilustrativo de especificación de huso horario (Sección 1 abajo)**: los 5 eventos públicos (FOMC, Apple, CPI, NVIDIA) ilustran la conversión aritmética entre la hora oficial ET de publicación y el formato UTC `YYYYMMDDTHHMMSS` de la especificación; se contrastarán contra las filas reales descargadas en `news_av.parquet` tras ejecutar `src.data.av_news`.
- **Verificación en FIXTURES sin red (`tests/test_av_news.py`, `tests/fixtures/av_news_sample.json`)**: la partición recursiva de ventanas de 1.000 elementos, la deduplicación por URL y el filtrado por `relevance_score >= 0.25` están verificados con tests unitarios sobre fixtures.

> Al activar la suscripción, tras ejecutar `--probe`, lanzar:
> ```bash
> python -m src.data.av_news --config configs/default.yaml
> ```

## 1. Esquema de conversión horaria `time_published` (ET -> UTC `YYYYMMDDTHHMMSS`)

*(Referencia de horarios públicos oficiales ET vs representación UTC esperada; pendiente de contrastar contra `news_av.parquet` real tras la descarga)*:

| # | Evento público de hora oficial conocida | Hora oficial de publicación (ET) | Representación UTC (`YYYYMMDDTHHMMSS`) | Diferencia |
|---|---|---|---|---|
| 1 | Comunicado FOMC (1 de mayo de 2024, EDT = UTC-4) | `2024-05-01 14:00:00 EDT` | `20240501T180000` | `+04:00` (UTC) |
| 2 | Comunicado FOMC (18 de diciembre de 2024, EST = UTC-5) | `2024-12-18 14:00:00 EST` | `20241218T190000` | `+05:00` (UTC) |
| 3 | Resultados Apple Q4 FY24 (31 de octubre de 2024, EDT = UTC-4) | `2024-10-31 16:30:00 EDT` | `20241031T203000` | `+04:00` (UTC) |
| 4 | Publicación CPI BLS (12 de junio de 2024, EDT = UTC-4) | `2024-06-12 08:30:00 EDT` | `20240612T123000` | `+04:00` (UTC) |
| 5 | Resultados NVIDIA Q4 FY24 (21 de febrero de 2024, EST = UTC-5) | `2024-02-21 16:20:00 EST` | `20240221T212000` | `+05:00` (UTC) |

## 2. Reglas verificadas por TDD sobre FIXTURES (`tests/test_av_news.py`)

- **Partición recursiva e idempotencia (fixture)**: cuando una ventana mensual devuelve `>= 1000` elementos y cubre más de 1 día, se divide recursivamente por la mitad hasta obtener `< 1000` elementos o llegar a 1 día; las subventanas ya guardadas en `raw/av_news/{ticker|topic}/` se reutilizan sin repetir llamadas HTTP.
- **Deduplicación y categorización (fixture)**: se deduplica por `url`, se filtran `symbols` a los tickers de `U` con `relevance_score >= 0.25`, asignando `category = "company"` si `symbols` no es vacío y `"macro_av"` en caso contrario (conservado solo para ablación), con `time_known = 1` y `source = "av"`.
- **Conteo real de llamadas y tabla mensual por ticker**: **PENDIENTE de descarga de Alpha Vantage**.

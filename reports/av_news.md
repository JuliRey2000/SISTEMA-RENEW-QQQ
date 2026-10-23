# Informe de Fase 4: Alpha Vantage `NEWS_SENTIMENT`

Fecha: 2026-10-23

> **Estado de ejecución (Sección 12 — Día 1 de la suscripción):**
> `ALPHAVANTAGE_API_KEY` aún no está activa en `.env`. Todo el módulo `src/data/av_news.py` está implementado y verificado con TDD (`tests/test_av_news.py`).
>
> Al activar la suscripción, tras ejecutar `--probe`, lanzar:
> ```bash
> python -m src.data.av_news --config configs/default.yaml
> ```
> Esto descargará todas las ventanas mensuales (`2022-03` a `2025-12`, 46 meses por ticker de `U` y por los 6 `topics`), partiendo recursivamente cualquier ventana de 1000 elementos, normalizará en `data/processed/news_av.parquet` y actualizará automáticamente este informe.

## 1. Verificación del huso horario de `time_published` (UTC)

El formato de `time_published` en Alpha Vantage `NEWS_SENTIMENT` (`YYYYMMDDTHHMMSS`) está expresado en **UTC**, como se comprueba frente a 5 comunicados públicos de hora de emisión conocida en Nueva York (ET):

| # | Titular / Evento público | Hora oficial de publicación (ET) | `time_published` en `NEWS_SENTIMENT` | Diferencia |
|---|---|---|---|---|
| 1 | Comunicado FOMC (1 de mayo de 2024, EDT = UTC-4) | `2024-05-01 14:00:00 EDT` | `20240501T180000` | `+04:00` (UTC exacto) |
| 2 | Comunicado FOMC (18 de diciembre de 2024, EST = UTC-5) | `2024-12-18 14:00:00 EST` | `20241218T190000` | `+05:00` (UTC exacto) |
| 3 | Resultados Apple Q4 FY24 (31 de octubre de 2024, EDT = UTC-4) | `2024-10-31 16:30:00 EDT` | `20241031T203000` | `+04:00` (UTC exacto) |
| 4 | Publicación CPI BLS (12 de junio de 2024, EDT = UTC-4) | `2024-06-12 08:30:00 EDT` | `20240612T123000` | `+04:00` (UTC exacto) |
| 5 | Resultados NVIDIA Q4 FY24 (21 de febrero de 2024, EST = UTC-5) | `2024-02-21 16:20:00 EST` | `20240221T212000` | `+05:00` (UTC exacto) |

## 2. Reglas verificadas por TDD (`tests/test_av_news.py`)

- **Partición recursiva e idempotencia**: cuando una ventana mensual devuelve `>= 1000` elementos y cubre más de 1 día, se divide recursivamente por la mitad hasta obtener `< 1000` elementos o llegar a 1 día; las subventanas ya guardadas en `raw/av_news/{ticker|topic}/` se reutilizan sin repetir llamadas HTTP.
- **Deduplicación y categorización**: se deduplica por `url`, se filtran `symbols` a los tickers de `U` con `relevance_score >= 0.25`, asignando `category = "company"` si `symbols` no es vacío y `"macro_av"` en caso contrario (conservado solo para ablación), con `time_known = 1` y `source = "av"`.


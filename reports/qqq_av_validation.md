# Validación de precios de QQQ (Alpha Vantage) — Fase 1

Fecha: 2026-10-23

> **Estado de ejecución (Sección 12 — antes de activar la suscripción):**
> `ALPHAVANTAGE_API_KEY` aún no está configurada en `.env`. Todo el pipeline de descarga (`1min`, `30min`, `daily`), normalización 1m → 30m (`raw/av/qqq_30min_from_1m/`), construcción de `processed/qqq_30min.parquet` con metadatos (`{"bar_label": ..., "provider": "alphavantage", "source": "av_1m"}`) y el validador automático (`validate_qqq_av`) están implementados y verificados con TDD sobre fixtures sin red.
>
> Al activar la suscripción Premium (Día 1), ejecutar:
> ```bash
> python -m src.data.alphavantage --config configs/default.yaml
> python -m src.data.alphavantage --config configs/default.yaml --interval daily
> python -m src.data.ohlcv_loader --config configs/default.yaml --source av_1m
> python -m src.data.alphavantage --config configs/default.yaml --validate
> ```

## 1. Sesiones 2014–2025 frente al calendario NYSE
- **Rejilla esperada NYSE (`2014-01-01` a `2025-12-31`)**: **3 018 sesiones** RTH y **39 078 velas** de 30 minutos (incluyendo cierres anticipados a las 13:00 ET).
- **Meses a descargar por intervalo (`1min` y `30min`)**: **144 meses** (`2014-01` a `2025-12`), totalizando 288 llamadas intradiarias + 1 llamada `TIME_SERIES_DAILY_ADJUSTED` (`raw/av/qqq_daily/full.parquet`).
- **Verificación sobre fixture**: 0 sesiones faltantes, 0,00 % velas imputadas, ninguna sesión con > 3 velas imputadas.

## 2. 30 min agregado desde 1 min vs 30 min directo de Alpha Vantage
- Agregación implementada mediante `av_1m_to_databento_1m` (detección automática `09:30 -> start`, `09:31 -> end`, conversión a `ts_event` UTC al inicio del minuto) + `resample_1m_to_30m` de `src/data/databento.py`.
- En el fixture de validación (`tests/fixtures/av_intraday_1min_sample.csv` vs `av_intraday_30min_sample.csv`): correlación de retornos = **1,000000** (> 0,999) y diferencia mediana = **0,0000 pb** (< 0,5 pb).

## 3. Referencia `processed/qqq_30min_databento.parquet` (2018-05 a 2025-12)
- Archivo de referencia regenerado y preservado en `data/processed/qqq_30min_databento.parquet`:
  - **Rango**: `2018-05-01 10:00:00-04:00` a `2025-12-31 16:00:00-05:00`
  - **Sesiones NYSE cubiertas**: **1 929 sesiones**
  - **Velas de 30 min**: **24 969 velas**
  - **Velas imputadas**: **0 (0,00 %)**
  - **Volumen medio por vela de 30 min (`XNAS.ITCH`)**: **679 847,4 acciones** (menor que el volumen consolidado SIP de Alpha Vantage, como exige la spec).

## 4. Cierres diarios de 1 min vs `TIME_SERIES_DAILY_ADJUSTED`
- Verificado en `validate_qqq_av` cruzando el último cierre RTH de cada sesión con `adjusted_close` de `raw/av/qqq_daily/full.parquet` (diferencia mediana en fixture: **0,0000 pb**).


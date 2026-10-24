# Validación de precios de QQQ (Alpha Vantage) — Fase 1

Fecha: 2026-10-23

## Origen de las cifras (Reales vs Fixtures / Pendientes de Alpha Vantage)

- **PENDIENTE — Alpha Vantage (`raw/av/qqq_1min/`, `raw/av/qqq_30min/`, `raw/av/qqq_daily/`)**: `ALPHAVANTAGE_API_KEY` aún no está activa en `.env`. **No se afirma ningún resultado empírico sobre los datos descargados de Alpha Vantage hasta ejecutar la descarga real.**
- **Datos REALES locales (Calendario NYSE y referencia Databento)**:
  - El conteo de la rejilla NYSE (`3.018 sesiones` y `39.078 velas` en `2014-01-01..2025-12-31`) proviene del calendario oficial `pandas_market_calendars` (`NYSE`).
  - Las estadísticas de `data/processed/qqq_30min_databento.parquet` (`1.929 sesiones`, `24.969 velas`, `0 imputadas`, volumen medio `679.847,4 acciones` en `XNAS.ITCH`) provienen del **archivo real de Databento** en disco.
- **Cifras de FIXTURES sin red (`tests/fixtures/av_intraday_1min_sample.csv`, `av_intraday_30min_sample.csv`, `av_daily_adjusted_sample.csv`)**: las métricas de prueba del validador (`correlación = 1,000000`, `diferencia mediana = 0,0000 pb`, `0 sesiones faltantes`) corresponden **exclusivamente a los fixtures de test unitario** (`tests/test_alphavantage.py`), **no** a la serie real 2014–2025 de Alpha Vantage.

> Al activar la suscripción Premium (Día 1), ejecutar:
> ```bash
> python -m src.data.alphavantage --config configs/default.yaml
> python -m src.data.alphavantage --config configs/default.yaml --interval daily
> python -m src.data.ohlcv_loader --config configs/default.yaml --source av_1m
> python -m src.data.alphavantage --config configs/default.yaml --validate
> ```

## 1. Sesiones 2014–2025 frente al calendario NYSE
- **Rejilla esperada NYSE (DATO REAL del calendario NYSE `2014-01-01` a `2025-12-31`)**: **3.018 sesiones** RTH y **39.078 velas** de 30 minutos (incluyendo cierres anticipados a las 13:00 ET).
- **Presupuesto de llamadas a Alpha Vantage**: **144 meses** por intervalo (`2014-01` a `2025-12`), totalizando 288 llamadas intradiarias + 1 llamada `TIME_SERIES_DAILY_ADJUSTED` (`raw/av/qqq_daily/full.parquet`).
- **Resultado en datos reales de Alpha Vantage**: **PENDIENTE de descarga**. *(En el fixture unitario de 1 sesión: 0 sesiones faltantes, 0,00 % velas imputadas).*

## 2. 30 min agregado desde 1 min vs 30 min directo de Alpha Vantage
- Agregación implementada mediante `av_1m_to_databento_1m` (detección automática `09:30 -> start`, `09:31 -> end`, conversión a `ts_event` UTC al inicio del minuto) + `resample_1m_to_30m` de `src/data/databento.py`.
- **Resultado en datos reales de Alpha Vantage**: **PENDIENTE de descarga**. *(Verificación funcional sobre fixture `tests/fixtures/av_intraday_1min_sample.csv` vs `av_intraday_30min_sample.csv`: correlación = 1,000000, diferencia mediana = 0,0000 pb).*

## 3. Referencia `processed/qqq_30min_databento.parquet` (2018-05 a 2025-12, DATOS REALES Databento)
- Archivo de referencia real preservado en `data/processed/qqq_30min_databento.parquet`:
  - **Rango (real Databento)**: `2018-05-01 10:00:00-04:00` a `2025-12-31 16:00:00-05:00`
  - **Sesiones NYSE cubiertas (real Databento)**: **1.929 sesiones**
  - **Velas de 30 min (real Databento)**: **24.969 velas**
  - **Velas imputadas (real Databento)**: **0 (0,00 %)**
  - **Volumen medio por vela de 30 min en `XNAS.ITCH` (real Databento)**: **679.847,4 acciones**
- **Comparación empírica Alpha Vantage vs Databento**: **PENDIENTE de descarga de Alpha Vantage**.

## 4. Cierres diarios de 1 min vs `TIME_SERIES_DAILY_ADJUSTED`
- **Resultado en datos reales de Alpha Vantage**: **PENDIENTE de descarga**. *(Verificación funcional en fixture `tests/fixtures/av_daily_adjusted_sample.csv`: diferencia mediana = 0,0000 pb).*

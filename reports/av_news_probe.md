# Sonda de Cobertura Alpha Vantage `NEWS_SENTIMENT` — Fase 4

Fecha: 2026-10-23

## Origen de las cifras (Reales vs Fixtures / Pendientes de Alpha Vantage)

- **PENDIENTE — Alpha Vantage (`NEWS_SENTIMENT`)**: `ALPHAVANTAGE_API_KEY` aún no está activa en `.env`. **No se afirma ninguna fecha de inicio de cobertura ni resultado de Alpha Vantage hasta ejecutar `--probe` con la suscripción activa.**
- **Verificación en FIXTURES sin red (`tests/test_av_news.py`)**: la función `run_probe` está probada con mocks/fixtures (`tests/fixtures/av_news_sample.json`), verificando que consulta `tickers=AAPL&time_from=20150101T0000&sort=EARLIEST&limit=50` y `topics=economy_monetary&time_from=20150101T0000&sort=EARLIEST&limit=50`, registra la fecha más antigua en este informe y lanza alerta si empieza antes de `2022-03-01`.

> Al activar la suscripción, el primer comando a ejecutar es:
> ```bash
> python -m src.data.av_news --config configs/default.yaml --probe
> ```

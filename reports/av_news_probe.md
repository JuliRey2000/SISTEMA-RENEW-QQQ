# Sonda de Cobertura Alpha Vantage `NEWS_SENTIMENT` — Fase 4

Fecha: 2026-10-23

> **Estado de ejecución (Sección 12 — Día 1 de la suscripción):**
> `ALPHAVANTAGE_API_KEY` aún no está activa en `.env`. Al activar la suscripción, el primer comando a ejecutar es:
> ```bash
> python -m src.data.av_news --config configs/default.yaml --probe
> ```
> La función `run_probe` consulta `tickers=AAPL&time_from=20150101T0000&sort=EARLIEST&limit=50` y `topics=economy_monetary&time_from=20150101T0000&sort=EARLIEST&limit=50`, escribe la fecha más antigua en este archivo y detiene la ejecución con una alerta explícita si la cobertura comienza antes de `2022-03-01` (tal como exige la Sección 6).


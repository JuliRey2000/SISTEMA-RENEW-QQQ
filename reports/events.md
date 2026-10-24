# Informe de Fase 6: Calendario de Eventos (`processed/events.parquet`)

## Origen de las cifras (Reales vs Fixtures)

- **Cifras de datos REALES descargados (`data/processed/events.parquet`)**: el conteo total y la tabla anual por tipo de evento provienen **100 % de datos reales descargados con red**:
  - **FOMC (`FOMC_DECISION`, `FOMC_MINUTES`)**: 181 eventos verificados contra `federalreserve.gov/monetarypolicy/fomccalendars.htm` y `fomchistorical2014..2020.htm` (`data/raw/fomc/calendars/`).
  - **FRED (`CPI` id=10, `PPI` id=46, `NFP` id=50)**: 412 fechas históricas reales de publicación a las 08:30 ET descargadas de `api.stlouisfed.org/fred/releases` y `fred/release/dates` (`data/raw/fred/`).
  - **SEC (`EARNINGS_{ENTITY}`)**: 1.691 presentaciones reales de formularios `8-K` con ítem `2.02` y timestamp exacto `acceptanceDateTime` extraídas de los 95 archivos JSON de `data.sec.gov/submissions/` (`data/raw/sec/submissions/`, incluyendo páginas históricas `files`) sobre las 40 entidades candidatas.
- **Verificación en FIXTURES sin red (`tests/test_events.py`)**: los tests unitarios emplean `tests/fixtures/fred_releases_sample.json`, `fred_release_dates_sample.json` y `sec_submissions_aapl_sample.json`. Ninguna cifra de esos fixtures aparece en la tabla inferior.

- **Total de eventos reales registrados**: **2,284**
- **Regla `known_since`**:
  - `FOMC_DECISION`, `FOMC_MINUTES`, `CPI`, `NFP`, `PPI`: `YYYY-01-01 00:00:00 ET` (calendarios oficiales publicados con antelación anual).
  - `EARNINGS_{ENTITY}` (SEC 8-K ítem `2.02`): `ts_et - 14 días` (aproximación documentada como limitación).

## Conteo por tipo de evento y año (Datos REALES)

| Tipo de evento | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `CPI` | 1 | 13 | 12 | 13 | 12 | 13 | 13 | 13 | 13 | 13 | 13 | 11 | **140** |
| `EARNINGS_AAPL` | 0 | 4 | 4 | 4 | 4 | 5 | 4 | 4 | 4 | 4 | 4 | 4 | **45** |
| `EARNINGS_ADBE` | 1 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **45** |
| `EARNINGS_ADP` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_AMAT` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 3 | 4 | **43** |
| `EARNINGS_AMD` | 0 | 5 | 4 | 4 | 5 | 4 | 4 | 4 | 5 | 4 | 4 | 4 | **47** |
| `EARNINGS_AMGN` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_AMZN` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_AVGO` | 0 | 0 | 0 | 0 | 3 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **31** |
| `EARNINGS_BKNG` | 0 | 4 | 5 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **45** |
| `EARNINGS_CELG` | 0 | 5 | 5 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | **25** |
| `EARNINGS_CHTR` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_CMCSA` | 0 | 4 | 4 | 4 | 3 | 5 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_COST` | 1 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **45** |
| `EARNINGS_CSCO` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_GILD` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 5 | 4 | 4 | 4 | 4 | **45** |
| `EARNINGS_GOOGL` | 0 | 1 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 5 | 4 | 4 | **42** |
| `EARNINGS_HON` | 0 | 4 | 5 | 6 | 4 | 4 | 5 | 4 | 4 | 6 | 6 | 5 | **53** |
| `EARNINGS_INTC` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 5 | 4 | 4 | 4 | 4 | **45** |
| `EARNINGS_INTU` | 0 | 4 | 4 | 5 | 6 | 4 | 6 | 6 | 6 | 4 | 4 | 4 | **53** |
| `EARNINGS_ISRG` | 0 | 5 | 5 | 5 | 5 | 5 | 6 | 5 | 5 | 5 | 5 | 5 | **56** |
| `EARNINGS_LIN` | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **28** |
| `EARNINGS_MDLZ` | 0 | 5 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **45** |
| `EARNINGS_META` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_MSFT` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_MU` | 0 | 5 | 4 | 4 | 4 | 4 | 3 | 5 | 4 | 4 | 4 | 4 | **45** |
| `EARNINGS_NFLX` | 0 | 4 | 4 | 4 | 4 | 6 | 4 | 4 | 4 | 4 | 4 | 4 | **46** |
| `EARNINGS_NVDA` | 0 | 4 | 4 | 4 | 4 | 5 | 4 | 4 | 5 | 4 | 4 | 4 | **46** |
| `EARNINGS_PEP` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_PYPL` | 0 | 1 | 5 | 4 | 4 | 7 | 6 | 4 | 4 | 4 | 4 | 4 | **47** |
| `EARNINGS_QCOM` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_REGN` | 0 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 7 | 7 | 6 | **60** |
| `EARNINGS_SBUX` | 0 | 4 | 4 | 4 | 4 | 4 | 5 | 4 | 4 | 4 | 5 | 4 | **46** |
| `EARNINGS_TMUS` | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **44** |
| `EARNINGS_TSLA` | 0 | 7 | 8 | 9 | 9 | 9 | 8 | 8 | 8 | 8 | 8 | 8 | **90** |
| `EARNINGS_TXN` | 0 | 4 | 4 | 4 | 5 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **45** |
| `EARNINGS_VRTX` | 0 | 5 | 5 | 5 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | **47** |
| `EARNINGS_WBA` | 0 | 3 | 4 | 4 | 5 | 3 | 4 | 4 | 4 | 4 | 4 | 3 | **42** |
| `FOMC_DECISION` | 1 | 8 | 8 | 8 | 8 | 9 | 10 | 8 | 8 | 8 | 8 | 8 | **92** |
| `FOMC_MINUTES` | 0 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 9 | **89** |
| `NFP` | 1 | 12 | 12 | 12 | 12 | 12 | 13 | 12 | 12 | 12 | 13 | 11 | **134** |
| `PPI` | 1 | 12 | 12 | 13 | 12 | 13 | 13 | 13 | 13 | 13 | 13 | 10 | **138** |
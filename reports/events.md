# Informe de Fase 6: Calendario de Eventos (`processed/events.parquet`)

- **Total de eventos registrados**: **180**
- **Regla `known_since`**:
  - `FOMC_DECISION`, `FOMC_MINUTES`, `CPI`, `NFP`, `PPI`: `YYYY-01-01 00:00:00 ET` (calendarios oficiales publicados con antelación anual).
  - `EARNINGS_{ENTITY}` (SEC 8-K ítem `2.02`): `ts_et - 14 días` (aproximación documentada como limitación).

## Conteo por tipo de evento y año

| Tipo de evento | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `FOMC_DECISION` | 1 | 8 | 8 | 8 | 8 | 8 | 10 | 8 | 8 | 8 | 8 | 8 | **91** |
| `FOMC_MINUTES` | 0 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 9 | **89** |
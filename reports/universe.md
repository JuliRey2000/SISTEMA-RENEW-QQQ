# Informe de Fase 2: Universo y Pesos Proxy del NDX

Fecha: 2026-10-23

> **Estado de ejecución (Sección 1 y Sección 12):**
> `SEC_USER_AGENT` y `ALPHAVANTAGE_API_KEY` aún no están definidos en `.env` (la Sección 1 prohíbe inventar o fijar en código un correo para el `User-Agent` de la SEC). Todo el módulo `src/data/universe.py` está implementado y verificado con TDD sin red (`tests/test_universe.py`).
>
> Al configurar `SEC_USER_AGENT` y `ALPHAVANTAGE_API_KEY` en `.env`, ejecutar:
> ```bash
> python -m src.data.universe --config configs/default.yaml --sec-only
> python -m src.data.universe --config configs/default.yaml
> ```
> Esto genera `data/processed/ndx_weights_monthly.parquet`, `data/processed/news_universe.json` y regenera automáticamente este informe con las tablas anuales completas.

## 1. Universo candidato explícito (40 entidades, 41 símbolos)

| Entidad | Tickers / Alias | CIK SEC | Notas |
|---|---|---|---|
| `AAPL` | `AAPL` | `0000320193` | Split 4:1 en 2020-08-31 |
| `MSFT` | `MSFT` | `0000789019` | — |
| `AMZN` | `AMZN` | `0001018724` | Split 20:1 en 2022-06-06 |
| `GOOGL` | `GOOGL`, `GOOG` | `0001652044` | Se suman `GOOGL + GOOG` como una entidad; split 20:1 en 2022-07-18 |
| `META` | `META`, `FB` | `0001326801` | Alias `FB` antes de 2022-06 |
| `NVDA` | `NVDA` | `0001045810` | Splits 4:1 (2021-07-20) y 10:1 (2024-06-10) |
| `TSLA` | `TSLA` | `0001318605` | Splits 5:1 (2020-08-31) y 3:1 (2022-08-25) |
| `AVGO` | `AVGO` | `0001730168` | Split 10:1 en 2024-07-15 |
| `COST` | `COST` | `0000909832` | — |
| `NFLX` | `NFLX` | `0001065280` | Split 7:1 en 2015-07-15 |
| `ADBE` | `ADBE` | `0000796343` | — |
| `PEP` | `PEP` | `0000077476` | — |
| `CSCO` | `CSCO` | `0000858877` | — |
| `INTC` | `INTC` | `0000050863` | — |
| `CMCSA` | `CMCSA` | `0001166691` | Split 2:1 en 2017-02-21 |
| `AMD` | `AMD` | `0000002488` | — |
| `QCOM` | `QCOM` | `0000804328` | — |
| `TXN` | `TXN` | `0000097476` | — |
| `TMUS` | `TMUS` | `0001283699` | — |
| `AMGN` | `AMGN` | `0000318154` | — |
| `PYPL` | `PYPL` | `0001633917` | — |
| `GILD` | `GILD` | `0000882095` | — |
| `CHTR` | `CHTR` | `0001091667` | — |
| `BKNG` | `BKNG`, `PCLN` | `0001075531` | Alias `PCLN` antes de 2018-02 |
| `SBUX` | `SBUX` | `0000829224` | Split 2:1 en 2015-04-09 |
| `MDLZ` | `MDLZ` | `0001103982` | — |
| `INTU` | `INTU` | `0000896878` | — |
| `ISRG` | `ISRG` | `0001035267` | Splits 3:1 en 2017-10-06 y 2021-10-05 |
| `AMAT` | `AMAT` | `0000006951` | — |
| `LIN` | `LIN` | `0001707925` | — |
| `ASML` | `ASML` | `0000937966` | ADR / IFRS (`ifrs-full/NumberOfSharesOutstanding`) |
| `PDD` | `PDD` | `0001737806` | ADR; excluida si carece de acciones en `companyfacts` |
| `HON` | `HON` | `0000773840` | — |
| `ADP` | `ADP` | `0000008670` | — |
| `VRTX` | `VRTX` | `0000875320` | — |
| `REGN` | `REGN` | `0000872589` | — |
| `MU` | `MU` | `0000723125` | — |
| `CELG` | `CELG` | `0000816284` | Adquirida por BMY en 2019-11 |
| `WBA` | `WBA` | `0001618921` | — |
| `BIDU` | `BIDU` | `0001329099` | ADR; excluida si carece de acciones en `companyfacts` |

## 2. Reglas verificadas por TDD (`tests/test_universe.py`)

1. **Causalidad estricta (`no-lookahead`)**: en cada fin de mes `M` solo se admiten hechos XBRL con `filed <= M`.
2. **Corrección de splits trimestrales**: entre la fecha de un split (`end_dt < split_dt <= M` y `filed_dt <= split_dt`) y la siguiente presentación a la SEC, las acciones se multiplican por `split_coefficient` de `TIME_SERIES_DAILY_ADJUSTED`.
3. **Fallback IFRS y exclusión de ADRs**: intenta en orden `dei/EntityCommonStockSharesOutstanding`, `us-gaap/CommonStockSharesOutstanding` y conceptos `ifrs-full/*Shares*`; si un ADR carece de concepto en unidades de acciones, se registra en `excluded_entities`.
4. **Suma de clases**: `GOOGL` y `GOOG` se agregan bajo la entidad `GOOGL`.


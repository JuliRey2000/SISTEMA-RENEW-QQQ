# Informe de Fase 2: Universo y Pesos Proxy del NDX

## Origen de las cifras

- **Acciones en circulación**: `companyfacts` de la SEC ya descargados en `data/raw/sec/companyfacts/` (CIK actual e históricos), procesados con `extract_shares_history` y `shares_at_month_end`.
- **Pesos mensuales**: PENDIENTES. Requieren los precios diarios de Alpha Vantage (`TIME_SERIES_DAILY_ADJUSTED`); este informe no afirma ningún peso ni ranking.

## 1. Cobertura de acciones por entidad (2014-12 a 2025-12)

- **Entidades candidatas**: **40** (43 símbolos contando alias)
- **Con serie de acciones**: **40**
- **Excluidas por no tener ningún concepto de acciones utilizable**: **0** -> `[]`
- **Regla de vigencia**: se usa el dato con `end` más reciente ya presentado (`filed <= fin de mes`); caduca a los 550 días.

| Entidad | Tickers / Alias | CIK (actual + históricos) | Conceptos XBRL usados | Filas | Primer `filed` | Último `filed` | Meses con dato | Último recuento |
|---|---|---|---|---:|---|---|---:|---:|
| `AAPL` | `AAPL` | `0000320193` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 373 | `2009-07-22` | `2026-07-31` | 133/133 | 14,594,180,000 |
| `MSFT` | `MSFT` | `0000789019` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 412 | `2009-10-23` | `2026-07-29` | 133/133 | 7,425,545,491 |
| `AMZN` | `AMZN` | `0001018724` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 428 | `2009-07-24` | `2026-07-31` | 133/133 | 10,786,313,572 |
| `GOOGL` | `GOOGL, GOOG` | `0001652044, 0001288776` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 166 | `2009-08-04` | `2026-07-23` | 133/133 | 12,230,000,000 |
| `META` | `META, FB` | `0001326801` | `WeightedAverageNumberOfSharesOutstandingBasic` | 130 | `2012-07-31` | `2026-10-22` | 133/133 | 2,552,000,000 |
| `NVDA` | `NVDA` | `0001045810` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 242 | `2009-08-20` | `2026-08-26` | 133/133 | 24,100,000,000 |
| `TSLA` | `TSLA` | `0001318605` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 283 | `2011-08-12` | `2026-10-22` | 133/133 | 3,952,757,946 |
| `AVGO` | `AVGO` | `0001730168, 0001649338, 0001441634` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 360 | `2011-03-10` | `2026-09-10` | 133/133 | 4,773,629,865 |
| `COST` | `COST` | `0000909832` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 415 | `2009-12-18` | `2026-10-07` | 133/133 | 443,129,349 |
| `NFLX` | `NFLX` | `0001065280` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 378 | `2009-07-31` | `2026-10-21` | 133/133 | 4,106,325,903 |
| `ADBE` | `ADBE` | `0000796343` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 367 | `2009-06-26` | `2026-09-22` | 133/133 | 389,200,000 |
| `PEP` | `PEP` | `0000077476` | `EntityCommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 225 | `2009-10-08` | `2026-10-08` | 133/133 | 1,362,741,092 |
| `CSCO` | `CSCO` | `0000858877` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 362 | `2009-11-18` | `2026-09-02` | 133/133 | 3,942,586,873 |
| `INTC` | `INTC` | `0000050863` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 362 | `2009-08-03` | `2026-07-24` | 133/133 | 5,044,000,000 |
| `CMCSA` | `CMCSA` | `0001166691` | `EntityCommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 151 | `2009-11-04` | `2026-10-22` | 133/133 | 3,554,000,000 |
| `AMD` | `AMD` | `0000002488` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 395 | `2010-08-04` | `2026-08-05` | 133/133 | 1,632,475,042 |
| `QCOM` | `QCOM` | `0000804328` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 372 | `2009-07-22` | `2026-07-29` | 133/133 | 1,050,000,000 |
| `TXN` | `TXN` | `0000097476` | `EntityCommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 226 | `2009-07-29` | `2026-10-23` | 133/133 | 913,770,316 |
| `TMUS` | `TMUS` | `0001283699` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 408 | `2010-08-09` | `2026-07-23` | 133/133 | 1,072,671,613 |
| `AMGN` | `AMGN` | `0000318154` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 367 | `2009-08-10` | `2026-08-05` | 133/133 | 540,632,005 |
| `PYPL` | `PYPL` | `0001633917` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 275 | `2015-07-29` | `2026-05-05` | 126/133 | 882,105,493 |
| `GILD` | `GILD` | `0000882095` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 361 | `2009-08-05` | `2026-08-06` | 133/133 | 1,239,955,155 |
| `CHTR` | `CHTR` | `0001091667` | `EntityCommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 153 | `2011-05-03` | `2026-07-24` | 133/133 | 120,121,017 |
| `BKNG` | `BKNG, PCLN` | `0001075531` | `EntityCommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 211 | `2010-08-04` | `2026-08-04` | 133/133 | 751,380,500 |
| `SBUX` | `SBUX` | `0000829224` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 326 | `2009-08-05` | `2026-07-29` | 133/133 | 1,140,000,000 |
| `MDLZ` | `MDLZ` | `0001103982` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 252 | `2009-08-05` | `2026-04-28` | 133/133 | 1,283,649,766 |
| `INTU` | `INTU` | `0000896878` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 258 | `2009-12-04` | `2026-09-09` | 133/133 | 267,236,000 |
| `ISRG` | `ISRG` | `0001035267` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 366 | `2009-07-23` | `2026-10-21` | 133/133 | 346,643,718 |
| `AMAT` | `AMAT` | `0000006951` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 267 | `2009-09-01` | `2026-08-20` | 133/133 | 793,597,443 |
| `LIN` | `LIN` | `0001707925` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 120 | `2018-11-09` | `2026-07-31` | 86/133 | 460,980,163 |
| `ASML` | `ASML` | `0000937966` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 109 | `2010-02-26` | `2026-02-25` | 133/133 | 385,417,665 |
| `PDD` | `PDD` | `0001737806` | `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 33 | `2019-04-24` | `2026-04-29` | 81/133 | 1,423,396,462 |
| `HON` | `HON` | `0000773840` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 301 | `2009-08-03` | `2026-10-22` | 133/133 | 317,358,518 |
| `ADP` | `ADP` | `0000008670` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 352 | `2009-11-06` | `2026-08-05` | 133/133 | 397,262,737 |
| `VRTX` | `VRTX` | `0000875320` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 396 | `2010-05-03` | `2026-08-04` | 133/133 | 253,460,924 |
| `REGN` | `REGN` | `0000872589` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 159 | `2010-07-28` | `2026-07-30` | 133/133 | 102,800,000 |
| `MU` | `MU` | `0000723125` | `EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 351 | `2010-01-12` | `2026-10-09` | 133/133 | 1,131,423,212 |
| `CELG` | `CELG` | `0000816284` | `EntityCommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 190 | `2009-07-31` | `2019-10-31` | 77/133 | 711,714,480 |
| `WBA` | `WBA` | `0001618921, 0000104207` | `EntityCommonStockSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasic` | 169 | `2010-01-05` | `2025-06-26` | 133/133 | 865,560,675 |
| `BIDU` | `BIDU` | `0001329099` | `WeightedAverageNumberOfSharesOutstandingBasic` | 6 | `2010-03-26` | `2011-03-29` | 0/133 | 34,805,362 |

## 2. Notas

- **Respaldo de media ponderada**: cuando el recuento puntual de una empresa lleva más de un trimestre sin actualizarse, se usa `WeightedAverageNumberOfSharesOutstandingBasic` del mismo `companyfacts` (caso de META, CMCSA, CHTR y REGN).
- **Alphabet**: las acciones son el total de las clases A, B y C y se valoran al precio medio de `GOOGL` y `GOOG`.
- **ADS**: el último recuento de la tabla está en unidades cotizadas (PDD: 1 ADS = 4 acciones ordinarias).
- **Entidades sin dato en parte del periodo**: la columna 'Meses con dato' lo muestra; esos meses la entidad no recibe peso.
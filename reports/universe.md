# Informe de Fase 2: Universo y Pesos Proxy del NDX

## Origen de las cifras (Reales vs Fixtures / Pendientes)

- **Cifras de datos REALES descargados (`data/raw/sec/companyfacts/`)**: los **40 archivos JSON** de `api/xbrl/companyfacts/CIK##########.json` (149,3 MB en disco) han sido descargados de la SEC y procesados con `extract_shares_history` (sumando clases por presentación `(end, filed, accn)` y deduplicando presentaciones repetidas).
- **Cifras PENDIENTES de Alpha Vantage (`TIME_SERIES_DAILY_ADJUSTED`)**: los precios de cierre sin ajustar y factores de split diarios de los candidatos requieren `ALPHAVANTAGE_API_KEY`. **No se afirma ningún peso mensual ni ranking anual de capitalización hasta descargar Alpha Vantage.**
- **Verificación en FIXTURES sin red (`tests/test_universe.py`)**: la lógica de causalidad (`filed <= fin de mes`), ajuste de splits trimestrales, suma de dos clases de acciones y valoración de Alphabet (`0.5 * (close_GOOGL + close_GOOG) * shares_totales`) está verificada sobre fixtures sintéticos/recortados.

## 1. Resumen real de `companyfacts` de la SEC (40 candidatos)

- **Entidades candidatas totales**: **40** (41 símbolos contando `GOOGL/GOOG`, `META/FB`, `BKNG/PCLN`)
- **Entidades con serie histórica de acciones en circulación extraída (datos reales SEC)**: **38**
- **Entidades excluidas por carecer de concepto de acciones ordinarias en `companyfacts` (datos reales SEC)**: **2** -> `['BIDU', 'META']`

| Entidad | Tickers / Alias | CIK SEC | Concepto XBRL extraído (real SEC) | Filas `(end, filed)` | Primer `filed` | Último `filed` | Último recuento (`shares`) |
|---|---|---|---|---:|---|---|---:|
| `AAPL` | `AAPL` | `0000320193` | `dei/EntityCommonStockSharesOutstanding` | 70 | `2009-07-22` | `2026-07-31` | 14,594,180,000 |
| `MSFT` | `MSFT` | `0000789019` | `dei/EntityCommonStockSharesOutstanding` | 68 | `2009-10-23` | `2026-07-29` | 7,425,545,491 |
| `AMZN` | `AMZN` | `0001018724` | `dei/EntityCommonStockSharesOutstanding` | 69 | `2009-07-24` | `2026-07-31` | 10,786,313,572 |
| `GOOGL` | `GOOGL, GOOG` | `0001652044` | `us-gaap/CommonStockSharesOutstanding` | 87 | `2016-02-11` | `2026-07-23` | 12,230,000,000 |
| `META` | `META, FB` | `0001326801` | *(sin concepto en unidades de acciones — excluida)* | 0 | - | - | - |
| `NVDA` | `NVDA` | `0001045810` | `dei/EntityCommonStockSharesOutstanding` | 69 | `2009-08-20` | `2026-08-26` | 24,100,000,000 |
| `TSLA` | `TSLA` | `0001318605` | `dei/EntityCommonStockSharesOutstanding` | 68 | `2011-08-12` | `2026-10-22` | 3,952,757,946 |
| `AVGO` | `AVGO` | `0001730168` | `dei/EntityCommonStockSharesOutstanding` | 34 | `2018-06-14` | `2026-09-10` | 4,773,629,865 |
| `COST` | `COST` | `0000909832` | `dei/EntityCommonStockSharesOutstanding` | 68 | `2009-12-18` | `2026-10-07` | 443,129,349 |
| `NFLX` | `NFLX` | `0001065280` | `dei/EntityCommonStockSharesOutstanding` | 72 | `2009-07-31` | `2026-10-21` | 4,106,325,903 |
| `ADBE` | `ADBE` | `0000796343` | `dei/EntityCommonStockSharesOutstanding` | 70 | `2009-06-26` | `2026-09-22` | 389,200,000 |
| `PEP` | `PEP` | `0000077476` | `dei/EntityCommonStockSharesOutstanding` | 70 | `2009-10-08` | `2026-10-08` | 1,362,741,092 |
| `CSCO` | `CSCO` | `0000858877` | `dei/EntityCommonStockSharesOutstanding` | 68 | `2009-11-18` | `2026-09-02` | 3,942,586,873 |
| `INTC` | `INTC` | `0000050863` | `dei/EntityCommonStockSharesOutstanding` | 69 | `2009-08-03` | `2026-07-24` | 5,044,000,000 |
| `CMCSA` | `CMCSA` | `0001166691` | `dei/EntityCommonStockSharesOutstanding` | 2 | `2009-11-04` | `2010-02-23` | 2,063,073,161 |
| `AMD` | `AMD` | `0000002488` | `dei/EntityCommonStockSharesOutstanding` | 65 | `2010-08-04` | `2026-08-05` | 1,632,475,042 |
| `QCOM` | `QCOM` | `0000804328` | `dei/EntityCommonStockSharesOutstanding` | 70 | `2009-07-22` | `2026-07-29` | 1,050,000,000 |
| `TXN` | `TXN` | `0000097476` | `dei/EntityCommonStockSharesOutstanding` | 70 | `2009-07-29` | `2026-10-23` | 913,770,316 |
| `TMUS` | `TMUS` | `0001283699` | `dei/EntityCommonStockSharesOutstanding` | 66 | `2010-08-09` | `2026-07-23` | 1,072,671,613 |
| `AMGN` | `AMGN` | `0000318154` | `dei/EntityCommonStockSharesOutstanding` | 69 | `2009-08-10` | `2026-08-05` | 540,632,005 |
| `PYPL` | `PYPL` | `0001633917` | `dei/EntityCommonStockSharesOutstanding` | 44 | `2015-07-29` | `2026-05-05` | 882,105,493 |
| `GILD` | `GILD` | `0000882095` | `dei/EntityCommonStockSharesOutstanding` | 69 | `2009-08-05` | `2026-08-06` | 1,239,955,155 |
| `CHTR` | `CHTR` | `0001091667` | `dei/EntityCommonStockSharesOutstanding` | 22 | `2011-05-03` | `2016-08-09` | 270,927,828 |
| `BKNG` | `BKNG, PCLN` | `0001075531` | `dei/EntityCommonStockSharesOutstanding` | 65 | `2010-08-04` | `2026-08-04` | 751,380,500 |
| `SBUX` | `SBUX` | `0000829224` | `dei/EntityCommonStockSharesOutstanding` | 71 | `2009-08-05` | `2026-07-29` | 1,140,000,000 |
| `MDLZ` | `MDLZ` | `0001103982` | `dei/EntityCommonStockSharesOutstanding` | 68 | `2009-08-05` | `2026-04-28` | 1,283,649,766 |
| `INTU` | `INTU` | `0000896878` | `dei/EntityCommonStockSharesOutstanding` | 68 | `2009-12-04` | `2026-09-09` | 267,236,000 |
| `ISRG` | `ISRG` | `0001035267` | `dei/EntityCommonStockSharesOutstanding` | 70 | `2009-07-23` | `2026-10-21` | 346,643,718 |
| `AMAT` | `AMAT` | `0000006951` | `dei/EntityCommonStockSharesOutstanding` | 70 | `2009-09-01` | `2026-08-20` | 793,597,443 |
| `LIN` | `LIN` | `0001707925` | `dei/EntityCommonStockSharesOutstanding` | 34 | `2017-10-30` | `2026-07-31` | 460,980,163 |
| `ASML` | `ASML` | `0000937966` | `dei/EntityCommonStockSharesOutstanding` | 17 | `2010-02-26` | `2026-02-25` | 385,417,665 |
| `PDD` | `PDD` | `0001737806` | `us-gaap/CommonStockSharesOutstanding` | 10 | `2019-04-24` | `2026-04-29` | 5,693,585,848 |
| `HON` | `HON` | `0000773840` | `dei/EntityCommonStockSharesOutstanding` | 71 | `2009-08-03` | `2026-10-22` | 317,358,518 |
| `ADP` | `ADP` | `0000008670` | `dei/EntityCommonStockSharesOutstanding` | 67 | `2009-11-06` | `2026-08-05` | 397,262,737 |
| `VRTX` | `VRTX` | `0000875320` | `dei/EntityCommonStockSharesOutstanding` | 66 | `2010-05-03` | `2026-08-04` | 253,460,924 |
| `REGN` | `REGN` | `0000872589` | `dei/EntityCommonStockSharesOutstanding` | 9 | `2010-07-28` | `2012-07-25` | 93,955,110 |
| `MU` | `MU` | `0000723125` | `dei/EntityCommonStockSharesOutstanding` | 65 | `2010-01-12` | `2026-10-09` | 1,131,423,212 |
| `CELG` | `CELG` | `0000816284` | `dei/EntityCommonStockSharesOutstanding` | 42 | `2009-07-31` | `2019-10-31` | 711,714,480 |
| `WBA` | `WBA` | `0001618921` | `dei/EntityCommonStockSharesOutstanding` | 46 | `2014-12-30` | `2025-06-26` | 865,560,675 |
| `BIDU` | `BIDU` | `0001329099` | *(sin concepto en unidades de acciones — excluida)* | 0 | - | - | - |

## 2. Notas sobre casos especiales en datos reales de la SEC

- **`GOOGL` (`Alphabet Inc.`, CIK `0001652044`)**: reporta acciones totales combinadas (Clases A + B + C) bajo `us-gaap/CommonStockSharesOutstanding` (87 pares `(end, filed)` desde `2016-02-11` hasta `2026-07-23`, último valor `12,230,000,000` acciones). Al calcular la capitalización se multiplica por la media de los cierres sin ajustar de `GOOGL` y `GOOG`.
- **`META` (`Meta Platforms, Inc.`, CIK `0001326801`) y `BIDU` (`Baidu, Inc.`, CIK `0001329099`)**: en el endpoint XBRL `companyfacts` de la SEC no exponen `dei/EntityCommonStockSharesOutstanding` ni `us-gaap/CommonStockSharesOutstanding` en unidades de acciones ordinarias (solo `WeightedAverageNumberOfSharesOutstandingBasic`), por lo que quedan registradas en `excluded_entities` tal como indica la Sección 4 de la spec.
- **`CMCSA` (`Comcast Corp`, CIK `0001166691`)**: solo reporta `dei/EntityCommonStockSharesOutstanding` hasta `2010-02-23` (2 filas).
- **`ASML` (`ASML Holding NV`, CIK `0000937966`) y `PDD` (`PDD Holdings Inc.`, CIK `0001737806`)**: sí exponen `dei/EntityCommonStockSharesOutstanding` / `us-gaap/CommonStockSharesOutstanding` en sus formularios `20-F` y quedan incluidas.
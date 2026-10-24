# Informe de Fase 3: Auditoría de FNSPID (2014-12 a 2023-12)

## Origen de las cifras (Reales vs Fixtures / Universo)

- **Cifras de datos REALES descargados (`data/processed/news_ndx.parquet`)**: todas las tablas y métricas de este informe provienen del procesamiento completo por chunks del corpus oficial **`Zihan1004/FNSPID`** (`Stock_news/nasdaq_exteral_data.csv`, **23.232.979.597 bytes = 21,64 GiB** en `data/raw/fnspid/`) descargado con red de Hugging Face, **no de fixtures**.
- **Alcance del filtro de símbolos**: dado que los pesos mensuales proxy requieren precios de Alpha Vantage (pendientes de descargar), este parquet está filtrado sobre el **superconjunto completo de 40 entidades candidatas (41 símbolos contando alias `META/FB`, `BKNG/PCLN`, `GOOGL/GOOG`)**. Cuando se genere `processed/news_universe.json` con los precios de Alpha Vantage, se restringirá al subconjunto top-20 `U`.
- **Verificación en FIXTURES sin red (`tests/test_fnspid.py`)**: los tests unitarios de deduplicación, marcas horarias y esquema usan CSV sintéticos generados en `tmp_path`.

- **Total de artículos únicos (datos reales FNSPID)**: **168,449**
- **Fecha del último artículo (`ts_utc`, datos reales FNSPID)**: `2023-12-31 00:00:00+00:00`
- **Artículos por día (mediana / p90, datos reales FNSPID)**: **43.0** / **107.0**

## 1. Artículos únicos por año y porcentaje con `time_known = 1` (Datos REALES)

| Año | Artículos únicos (real) | `% time_known = 1` (real) | Longitud mediana `Article` (chars, real) |
|---|---:|---:|---:|
| 2014 | 678 | 0.0 % | 2,441 |
| 2015 | 9,839 | 0.0 % | 1,754 |
| 2016 | 11,367 | 0.0 % | 1,734 |
| 2017 | 16,540 | 0.0 % | 2,314 |
| 2018 | 20,056 | 0.0 % | 1,546 |
| 2019 | 20,983 | 0.0 % | 0 |
| 2020 | 18,730 | 1.4 % | 1,765 |
| 2021 | 11,472 | 0.0 % | 4,160 |
| 2022 | 22,326 | 0.0 % | 4,389 |
| 2023 | 36,458 | 0.4 % | 4,256 |

## 2. Artículos únicos por ticker de `U` y año

| Ticker | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `AAPL` | 0 | 0 | 0 | 0 | 0 | 0 | 473 | 0 | 3096 | 5769 | **9,338** |
| `ADBE` | 60 | 329 | 414 | 569 | 689 | 563 | 554 | 416 | 614 | 1097 | **5,305** |
| `ADP` | 22 | 228 | 268 | 514 | 543 | 427 | 133 | 0 | 0 | 49 | **2,184** |
| `AMAT` | 3 | 146 | 368 | 849 | 571 | 379 | 460 | 357 | 377 | 606 | **4,116** |
| `AMD` | 0 | 0 | 34 | 1390 | 926 | 890 | 1063 | 812 | 1864 | 2160 | **9,139** |
| `AMGN` | 64 | 511 | 474 | 600 | 494 | 382 | 456 | 331 | 556 | 761 | **4,629** |
| `AMZN` | 0 | 0 | 0 | 0 | 0 | 0 | 278 | 0 | 0 | 4782 | **5,060** |
| `ASML` | 4 | 213 | 157 | 275 | 492 | 312 | 212 | 215 | 339 | 573 | **2,792** |
| `AVGO` | 23 | 173 | 351 | 811 | 1119 | 1077 | 302 | 0 | 0 | 7 | **3,863** |
| `BIDU` | 32 | 547 | 562 | 582 | 689 | 850 | 660 | 500 | 394 | 560 | **5,376** |
| `BKNG` | 0 | 0 | 0 | 0 | 181 | 190 | 270 | 264 | 367 | 628 | **1,900** |
| `CHTR` | 4 | 181 | 218 | 275 | 165 | 396 | 293 | 133 | 175 | 302 | **2,142** |
| `CMCSA` | 42 | 959 | 1057 | 1127 | 1013 | 709 | 728 | 525 | 613 | 748 | **7,521** |
| `COST` | 32 | 409 | 482 | 756 | 547 | 438 | 638 | 524 | 1080 | 1157 | **6,063** |
| `CSCO` | 0 | 0 | 124 | 251 | 220 | 446 | 476 | 0 | 0 | 0 | **1,517** |
| `FB` | 0 | 0 | 0 | 0 | 0 | 0 | 432 | 0 | 0 | 0 | **432** |
| `GILD` | 132 | 1271 | 1120 | 1066 | 1635 | 1367 | 2232 | 398 | 535 | 498 | **10,254** |
| `GOOG` | 0 | 0 | 0 | 0 | 47 | 2142 | 2080 | 1474 | 1878 | 2309 | **9,930** |
| `GOOGL` | 0 | 0 | 0 | 0 | 298 | 768 | 686 | 0 | 0 | 0 | **1,752** |
| `INTC` | 0 | 0 | 0 | 26 | 2125 | 2707 | 1558 | 1212 | 1400 | 2112 | **11,140** |
| `INTU` | 1 | 130 | 187 | 211 | 312 | 461 | 184 | 0 | 0 | 0 | **1,486** |
| `LIN` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | **7** |
| `MDLZ` | 3 | 283 | 324 | 241 | 322 | 284 | 127 | 0 | 0 | 0 | **1,584** |
| `MSFT` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2680 | 6057 | **8,737** |
| `MU` | 33 | 715 | 612 | 1374 | 1705 | 1018 | 560 | 547 | 735 | 881 | **8,180** |
| `NFLX` | 0 | 0 | 295 | 759 | 785 | 800 | 389 | 0 | 0 | 0 | **3,028** |
| `NVDA` | 9 | 180 | 337 | 615 | 526 | 508 | 309 | 713 | 2367 | 5636 | **11,200** |
| `PCLN` | 20 | 273 | 221 | 156 | 34 | 0 | 0 | 0 | 0 | 0 | **704** |
| `PDD` | 0 | 0 | 0 | 0 | 20 | 64 | 205 | 272 | 371 | 596 | **1,528** |
| `PEP` | 32 | 473 | 549 | 644 | 592 | 466 | 484 | 455 | 694 | 997 | **5,386** |
| `PYPL` | 0 | 91 | 273 | 530 | 618 | 502 | 653 | 1279 | 1093 | 1183 | **6,222** |
| `QCOM` | 52 | 911 | 664 | 473 | 1127 | 1011 | 670 | 568 | 833 | 1079 | **7,388** |
| `REGN` | 3 | 370 | 549 | 531 | 637 | 552 | 422 | 0 | 0 | 118 | **3,182** |
| `SBUX` | 42 | 452 | 698 | 719 | 957 | 806 | 1164 | 649 | 904 | 886 | **7,277** |
| `TMUS` | 43 | 405 | 429 | 645 | 410 | 463 | 474 | 364 | 446 | 597 | **4,276** |
| `TSLA` | 0 | 0 | 0 | 0 | 0 | 733 | 1142 | 0 | 3170 | 5542 | **10,587** |
| `TXN` | 37 | 538 | 526 | 734 | 986 | 933 | 414 | 276 | 456 | 558 | **5,458** |
| `VRTX` | 20 | 255 | 237 | 427 | 709 | 701 | 558 | 332 | 648 | 647 | **4,534** |
| `WBA` | 3 | 417 | 535 | 838 | 1198 | 1295 | 691 | 589 | 639 | 801 | **7,006** |

## 3. Histograma por hora ET (`time_known = 1`)

| Hora ET | Artículos |
|---|---|
| `00:00` | 35 |
| `01:00` | 34 |
| `02:00` | 38 |
| `03:00` | 29 |
| `04:00` | 40 |
| `05:00` | 22 |
| `06:00` | 21 |
| `07:00` | 18 |
| `08:00` | 13 |
| `09:00` | 12 |
| `10:00` | 7 |
| `11:00` | 9 |
| `12:00` | 10 |
| `13:00` | 11 |
| `14:00` | 11 |
| `15:00` | 7 |
| `16:00` | 15 |
| `17:00` | 9 |
| `18:00` | 9 |
| `19:00` | 1 |
| `20:00` | 10 |
| `21:00` | 18 |
| `22:00` | 18 |
| `23:00` | 33 |

## 4. Top 15 publishers por año

### Año 2014
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 454 | 0.0 % |
| 2 | Charles Gross | 32 | 0.0 % |
| 3 | Paul Quintaro | 31 | 0.0 % |
| 4 | Eddie Staley | 21 | 0.0 % |
| 5 | Hal Lindon | 19 | 0.0 % |
| 6 | Monica Gerson | 17 | 0.0 % |
| 7 | Kevin Riley | 12 | 0.0 % |
| 8 | Lisa Levin | 10 | 0.0 % |
| 9 | Investor's Business Daily | 9 | 0.0 % |
| 10 | Zacks | 8 | 0.0 % |
| 11 | John Seward | 7 | 0.0 % |
| 12 | Dwight Einhorn | 6 | 0.0 % |
| 13 | Alex Furno | 5 | 0.0 % |
| 14 | Garrett Cook | 5 | 0.0 % |
| 15 | GuruFocus | 4 | 0.0 % |

### Año 2015
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 5,595 | 0.0 % |
| 2 | Paul Quintaro | 634 | 0.0 % |
| 3 | Charles Gross | 540 | 0.0 % |
| 4 | Monica Gerson | 415 | 0.0 % |
| 5 | Seeking Alpha | 376 | 0.0 % |
| 6 | Zacks | 242 | 0.0 % |
| 7 | Lisa Levin | 221 | 0.0 % |
| 8 | Hal Lindon | 161 | 0.0 % |
| 9 | Investor's Business Daily | 146 | 0.0 % |
| 10 | Jayson Derrick | 141 | 0.0 % |
| 11 | Eddie Staley | 140 | 0.0 % |
| 12 | Javier Hasse | 125 | 0.0 % |
| 13 | Wayne Duggan | 120 | 0.0 % |
| 14 | John Seward | 81 | 0.0 % |
| 15 | Craig Jones | 69 | 0.0 % |

### Año 2016
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 6,355 | 0.0 % |
| 2 | Paul Quintaro | 861 | 0.0 % |
| 3 | Seeking Alpha | 758 | 0.0 % |
| 4 | Monica Gerson | 460 | 0.0 % |
| 5 | Charles Gross | 406 | 0.0 % |
| 6 | Lisa Levin | 321 | 0.0 % |
| 7 | Investor's Business Daily | 259 | 0.0 % |
| 8 | Eddie Staley | 225 | 0.0 % |
| 9 | Jayson Derrick | 175 | 0.0 % |
| 10 | Manikandan Raman | 164 | 0.0 % |
| 11 | Jim Swanson | 132 | 0.0 % |
| 12 | Javier Hasse | 132 | 0.0 % |
| 13 | Wayne Duggan | 126 | 0.0 % |
| 14 | R. Chandrasekaran | 98 | 0.0 % |
| 15 | Benzinga News Desk | 97 | 0.0 % |

### Año 2017
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 10,177 | 0.0 % |
| 2 | Paul Quintaro | 1,161 | 0.0 % |
| 3 | Lisa Levin | 677 | 0.0 % |
| 4 | Zacks | 646 | 0.0 % |
| 5 | Charles Gross | 438 | 0.0 % |
| 6 | Seeking Alpha | 415 | 0.0 % |
| 7 | Investor's Business Daily | 371 | 0.0 % |
| 8 | Hal Lindon | 332 | 0.0 % |
| 9 | Jayson Derrick | 323 | 0.0 % |
| 10 | GuruFocus | 258 | 0.0 % |
| 11 | Shanthi Rexaline | 221 | 0.0 % |
| 12 | Wayne Duggan | 194 | 0.0 % |
| 13 | Craig Jones | 172 | 0.0 % |
| 14 | Elizabeth Balboa | 152 | 0.0 % |
| 15 | Benzinga News Desk | 79 | 0.0 % |

### Año 2018
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 10,901 | 0.0 % |
| 2 | Seeking Alpha | 2,289 | 0.0 % |
| 3 | Zacks | 1,338 | 0.0 % |
| 4 | Benzinga Newsdesk | 1,147 | 0.1 % |
| 5 | Lisa Levin | 643 | 0.6 % |
| 6 | GuruFocus | 396 | 0.0 % |
| 7 | Vick Meyer | 330 | 0.3 % |
| 8 | Paul Quintaro | 310 | 0.3 % |
| 9 | Charles Gross | 289 | 0.0 % |
| 10 | Investor's Business Daily | 274 | 0.0 % |
| 11 | Jayson Derrick | 236 | 0.0 % |
| 12 | Benzinga_Newsdesk | 228 | 0.0 % |
| 13 | Eddie Staley | 221 | 0.0 % |
| 14 | Hal Lindon | 168 | 0.0 % |
| 15 | Shanthi Rexaline | 158 | 0.0 % |

### Año 2019
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 8,644 | 0.0 % |
| 2 | Seeking Alpha | 2,774 | 0.0 % |
| 3 | Benzinga Newsdesk | 2,126 | 0.0 % |
| 4 | Zacks | 1,560 | 0.0 % |
| 5 | GuruFocus | 810 | 0.0 % |
| 6 | Lisa Levin | 718 | 0.0 % |
| 7 | Benzinga_Newsdesk | 601 | 0.0 % |
| 8 | Investor's Business Daily | 540 | 0.0 % |
| 9 | Charles Gross | 487 | 0.0 % |
| 10 | Vick Meyer | 463 | 0.0 % |
| 11 | TalkMarkets | 389 | 0.0 % |
| 12 | Jayson Derrick | 204 | 0.0 % |
| 13 | Shanthi Rexaline | 201 | 0.0 % |
| 14 | Wayne Duggan | 183 | 0.0 % |
| 15 | JJ Kinahan | 171 | 0.0 % |

### Año 2020
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 10,677 | 0.0 % |
| 2 | Benzinga Newsdesk | 1,813 | 4.9 % |
| 3 | GuruFocus | 1,321 | 0.0 % |
| 4 | Zacks | 834 | 0.0 % |
| 5 | Lisa Levin | 478 | 1.9 % |
| 6 | Vick Meyer | 419 | 4.5 % |
| 7 | TalkMarkets | 414 | 0.0 % |
| 8 | Benzinga_Newsdesk | 341 | 2.9 % |
| 9 | Investor's Business Daily | 306 | 0.0 % |
| 10 | Charles Gross | 305 | 3.0 % |
| 11 | Neer Varshney | 243 | 2.9 % |
| 12 | Shanthi Rexaline | 191 | 8.9 % |
| 13 | Shivdeep Dhaliwal | 138 | 2.9 % |
| 14 | JJ Kinahan | 121 | 3.3 % |
| 15 | Wayne Duggan | 106 | 4.7 % |

### Año 2021
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 11,472 | 0.0 % |

### Año 2022
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 22,326 | 0.0 % |

### Año 2023
| # | Publisher | Artículos | `% time_known = 1` |
|---|---|---|---|
| 1 | (vacío) | 36,458 | 0.4 % |

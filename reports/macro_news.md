# Informe de Fase 5: Noticias Macro (NYT Archive + FOMC)

## 1. Resumen NYT Archive API
- **Total artículos NYT filtrados**: **58,525**
- **Porcentaje con `time_known = 0`**: **100.00 %**
- **Artículos con `pub_date` en la hora 05 ET**: **11.9 %**. No es la edición impresa: es publicación programada. La Archive API devuelve `pub_date` de la **primera** publicación y el titular de la **última** versión, de modo que un titular puede enunciar un hecho posterior a su `pub_date` (p. ej. el resultado de una reunión del FOMC con `pub_date` 05:00 ET). Por eso todo NYT se trata como `time_known = 0` salvo que se active `news.nyt.intraday_time` (ablación contaminada).

| Mes | Artículos filtrados | `% time_known = 0` |
|---|---:|---:|
| `2014-12` | 928 | 100.0 % |
| `2015-01` | 874 | 100.0 % |
| `2015-02` | 811 | 100.0 % |
| `2015-03` | 793 | 100.0 % |
| `2015-04` | 782 | 100.0 % |
| `2015-05` | 700 | 100.0 % |
| `2015-06` | 757 | 100.0 % |
| `2015-07` | 779 | 100.0 % |
| `2015-08` | 613 | 100.0 % |
| `2015-09` | 679 | 100.0 % |
| `2015-10` | 859 | 100.0 % |
| `2015-11` | 721 | 100.0 % |
| `2015-12` | 678 | 100.0 % |
| `2016-01` | 712 | 100.0 % |
| `2016-02` | 683 | 100.0 % |
| `2016-03` | 713 | 100.0 % |
| `2016-04` | 699 | 100.0 % |
| `2016-05` | 644 | 100.0 % |
| `2016-06` | 632 | 100.0 % |
| `2016-07` | 591 | 100.0 % |
| `2016-08` | 479 | 100.0 % |
| `2016-09` | 549 | 100.0 % |
| `2016-10` | 547 | 100.0 % |
| `2016-11` | 518 | 100.0 % |
| `2016-12` | 502 | 100.0 % |
| `2017-01` | 474 | 100.0 % |
| `2017-02` | 440 | 100.0 % |
| `2017-03` | 525 | 100.0 % |
| `2017-04` | 521 | 100.0 % |
| `2017-05` | 554 | 100.0 % |
| `2017-06` | 536 | 100.0 % |
| `2017-07` | 489 | 100.0 % |
| `2017-08` | 460 | 100.0 % |
| `2017-09` | 413 | 100.0 % |
| `2017-10` | 496 | 100.0 % |
| `2017-11` | 498 | 100.0 % |
| `2017-12` | 394 | 100.0 % |
| `2018-01` | 481 | 100.0 % |
| `2018-02` | 398 | 100.0 % |
| `2018-03` | 493 | 100.0 % |
| `2018-04` | 420 | 100.0 % |
| `2018-05` | 410 | 100.0 % |
| `2018-06` | 440 | 100.0 % |
| `2018-07` | 416 | 100.0 % |
| `2018-08` | 374 | 100.0 % |
| `2018-09` | 364 | 100.0 % |
| `2018-10` | 405 | 100.0 % |
| `2018-11` | 403 | 100.0 % |
| `2018-12` | 374 | 100.0 % |
| `2019-01` | 424 | 100.0 % |
| `2019-02` | 305 | 100.0 % |
| `2019-03` | 396 | 100.0 % |
| `2019-04` | 378 | 100.0 % |
| `2019-05` | 365 | 100.0 % |
| `2019-06` | 333 | 100.0 % |
| `2019-07` | 357 | 100.0 % |
| `2019-08` | 337 | 100.0 % |
| `2019-09` | 336 | 100.0 % |
| `2019-10` | 399 | 100.0 % |
| `2019-11` | 344 | 100.0 % |
| `2019-12` | 288 | 100.0 % |
| `2020-01` | 366 | 100.0 % |
| `2020-02` | 329 | 100.0 % |
| `2020-03` | 464 | 100.0 % |
| `2020-04` | 416 | 100.0 % |
| `2020-05` | 398 | 100.0 % |
| `2020-06` | 414 | 100.0 % |
| `2020-07` | 458 | 100.0 % |
| `2020-08` | 376 | 100.0 % |
| `2020-09` | 369 | 100.0 % |
| `2020-10` | 450 | 100.0 % |
| `2020-11` | 378 | 100.0 % |
| `2020-12` | 409 | 100.0 % |
| `2021-01` | 414 | 100.0 % |
| `2021-02` | 410 | 100.0 % |
| `2021-03` | 489 | 100.0 % |
| `2021-04` | 436 | 100.0 % |
| `2021-05` | 413 | 100.0 % |
| `2021-06` | 388 | 100.0 % |
| `2021-07` | 391 | 100.0 % |
| `2021-08` | 344 | 100.0 % |
| `2021-09` | 384 | 100.0 % |
| `2021-10` | 432 | 100.0 % |
| `2021-11` | 380 | 100.0 % |
| `2021-12` | 373 | 100.0 % |
| `2022-01` | 400 | 100.0 % |
| `2022-02` | 388 | 100.0 % |
| `2022-03` | 434 | 100.0 % |
| `2022-04` | 376 | 100.0 % |
| `2022-05` | 354 | 100.0 % |
| `2022-06` | 382 | 100.0 % |
| `2022-07` | 385 | 100.0 % |
| `2022-08` | 365 | 100.0 % |
| `2022-09` | 361 | 100.0 % |
| `2022-10` | 370 | 100.0 % |
| `2022-11` | 349 | 100.0 % |
| `2022-12` | 321 | 100.0 % |
| `2023-01` | 319 | 100.0 % |
| `2023-02` | 312 | 100.0 % |
| `2023-03` | 370 | 100.0 % |
| `2023-04` | 312 | 100.0 % |
| `2023-05` | 364 | 100.0 % |
| `2023-06` | 309 | 100.0 % |
| `2023-07` | 322 | 100.0 % |
| `2023-08` | 290 | 100.0 % |
| `2023-09` | 368 | 100.0 % |
| `2023-10` | 342 | 100.0 % |
| `2023-11` | 313 | 100.0 % |
| `2023-12` | 284 | 100.0 % |
| `2024-01` | 323 | 100.0 % |
| `2024-02` | 297 | 100.0 % |
| `2024-03` | 337 | 100.0 % |
| `2024-04` | 319 | 100.0 % |
| `2024-05` | 308 | 100.0 % |
| `2024-06` | 284 | 100.0 % |
| `2024-07` | 335 | 100.0 % |
| `2024-08` | 309 | 100.0 % |
| `2024-09` | 318 | 100.0 % |
| `2024-10` | 311 | 100.0 % |
| `2024-11` | 300 | 100.0 % |
| `2024-12` | 325 | 100.0 % |
| `2025-01` | 405 | 100.0 % |
| `2025-02` | 342 | 100.0 % |
| `2025-03` | 400 | 100.0 % |
| `2025-04` | 477 | 100.0 % |
| `2025-05` | 378 | 100.0 % |
| `2025-06` | 307 | 100.0 % |
| `2025-07` | 356 | 100.0 % |
| `2025-08` | 320 | 100.0 % |
| `2025-09` | 389 | 100.0 % |
| `2025-10` | 402 | 100.0 % |
| `2025-11` | 315 | 100.0 % |
| `2025-12` | 314 | 100.0 % |

## 2. Documentos del FOMC

- **Documentos en el calendario**: **181**
- **Con texto extraído**: **181**
- **Ausentes en `raw/fomc/`**: **0** `[]`
- **Sin texto extraíble**: **0** `[]`

| Año | `FOMC_DECISION` | `FOMC_MINUTES` | Total |
|---|---:|---:|---:|
| 2014 | 1 | 0 | **1** |
| 2015 | 8 | 8 | **16** |
| 2016 | 8 | 8 | **16** |
| 2017 | 8 | 8 | **16** |
| 2018 | 8 | 8 | **16** |
| 2019 | 9 | 8 | **17** |
| 2020 | 10 | 8 | **18** |
| 2021 | 8 | 8 | **16** |
| 2022 | 8 | 8 | **16** |
| 2023 | 8 | 8 | **16** |
| 2024 | 8 | 8 | **16** |
| 2025 | 8 | 9 | **17** |
| **Total** | **92** | **89** | **181** |

### Longitud del texto y titulares

| Tipo | Documentos | Caracteres (mín / mediana / máx) | Titulares distintos |
|---|---:|---|---:|
| `FOMC_DECISION` | 92 | 781 / 2,703 / 5,040 | 52 |
| `FOMC_MINUTES` | 89 | 5,705 / 10,489 / 20,689 | 67 |

Ejemplos de titular (`title`):

- `FOMC_DECISION` 2014-12-17: To support continued progress toward maximum employment and price stability, the Committee today reaffirmed its view that the current 0 to 1/4 percent target range for the federal funds rate remains appropriate.
- `FOMC_DECISION` 2020-04-29: In light of these developments, the Committee decided to maintain the target range for the federal funds rate at 0 to 1/4 percent.
- `FOMC_DECISION` 2025-12-10: In support of its goals and in light of the shift in the balance of risks, the Committee decided to lower the target range for the federal funds rate by 1/4 percentage point to 3-1/2 to 3‑3/4 percent.
- `FOMC_MINUTES` 2015-01-07: In their discussion of monetary policy for the period ahead, members judged that information received since the FOMC met in October indicated that economic activity was expanding at a moderate pace.
- `FOMC_MINUTES` 2020-07-01: In their discussion of monetary policy for this meeting, members agreed that the coronavirus outbreak was causing tremendous human and economic hardship across the United States and around the world.
- `FOMC_MINUTES` 2025-12-30: In their discussions of the monetary policy decision for this meeting, members agreed that available indicators suggested that economic activity had been expanding at a moderate pace.
# Informe de Fase 5: Noticias Macro (NYT Archive + FOMC)

## Origen de las cifras (Reales vs Fixtures)

- **Cifras de datos REALES descargados**: tanto el resumen de **NYT Archive API** (`data/raw/nyt/YYYY-MM.json`, 133 meses `2014-12` a `2025-12`) como el inventario y texto de **documentos del FOMC** (`data/raw/fomc/*.html`, 181 documentos oficiales + calendarios históricos en `data/raw/fomc/calendars/`) provienen íntegramente de descargas reales con red, sin usar fixtures.
- **Verificación en FIXTURES (`tests/test_nyt_fomc.py`)**: los tests unitarios sin red validan el filtro editorial/keywords, la detección de `time_known = 0` (`tests/fixtures/nyt_archive_sample.json`) y el parser HTML del FOMC (`tests/fixtures/fomc_statement_sample.html`).

## 1. Resumen NYT Archive API (Datos REALES)
- **Total artículos NYT filtrados (datos reales)**: **63,488**
- **Porcentaje con `time_known = 0` (medianoche ET/UTC o marca repetida anómala, datos reales)**: **0.00 %**

| Mes | Artículos filtrados (real) | `% time_known = 0` (real) |
|---|---:|---:|
| `2014-12` | 981 | 0.0 % |
| `2015-01` | 921 | 0.0 % |
| `2015-02` | 866 | 0.0 % |
| `2015-03` | 855 | 0.0 % |
| `2015-04` | 846 | 0.0 % |
| `2015-05` | 760 | 0.0 % |
| `2015-06` | 829 | 0.0 % |
| `2015-07` | 862 | 0.0 % |
| `2015-08` | 660 | 0.0 % |
| `2015-09` | 745 | 0.0 % |
| `2015-10` | 927 | 0.0 % |
| `2015-11` | 785 | 0.0 % |
| `2015-12` | 734 | 0.0 % |
| `2016-01` | 760 | 0.0 % |
| `2016-02` | 729 | 0.0 % |
| `2016-03` | 765 | 0.0 % |
| `2016-04` | 739 | 0.0 % |
| `2016-05` | 677 | 0.0 % |
| `2016-06` | 667 | 0.0 % |
| `2016-07` | 623 | 0.0 % |
| `2016-08` | 510 | 0.0 % |
| `2016-09` | 587 | 0.0 % |
| `2016-10` | 569 | 0.0 % |
| `2016-11` | 550 | 0.0 % |
| `2016-12` | 527 | 0.0 % |
| `2017-01` | 499 | 0.0 % |
| `2017-02` | 462 | 0.0 % |
| `2017-03` | 573 | 0.0 % |
| `2017-04` | 556 | 0.0 % |
| `2017-05` | 582 | 0.0 % |
| `2017-06` | 555 | 0.0 % |
| `2017-07` | 503 | 0.0 % |
| `2017-08` | 484 | 0.0 % |
| `2017-09` | 433 | 0.0 % |
| `2017-10` | 515 | 0.0 % |
| `2017-11` | 530 | 0.0 % |
| `2017-12` | 420 | 0.0 % |
| `2018-01` | 494 | 0.0 % |
| `2018-02` | 423 | 0.0 % |
| `2018-03` | 520 | 0.0 % |
| `2018-04` | 439 | 0.0 % |
| `2018-05` | 436 | 0.0 % |
| `2018-06` | 460 | 0.0 % |
| `2018-07` | 433 | 0.0 % |
| `2018-08` | 426 | 0.0 % |
| `2018-09` | 386 | 0.0 % |
| `2018-10` | 419 | 0.0 % |
| `2018-11` | 425 | 0.0 % |
| `2018-12` | 398 | 0.0 % |
| `2019-01` | 446 | 0.0 % |
| `2019-02` | 321 | 0.0 % |
| `2019-03` | 412 | 0.0 % |
| `2019-04` | 387 | 0.0 % |
| `2019-05` | 394 | 0.0 % |
| `2019-06` | 362 | 0.0 % |
| `2019-07` | 385 | 0.0 % |
| `2019-08` | 360 | 0.0 % |
| `2019-09` | 360 | 0.0 % |
| `2019-10` | 419 | 0.0 % |
| `2019-11` | 358 | 0.0 % |
| `2019-12` | 311 | 0.0 % |
| `2020-01` | 380 | 0.0 % |
| `2020-02` | 351 | 0.0 % |
| `2020-03` | 488 | 0.0 % |
| `2020-04` | 443 | 0.0 % |
| `2020-05` | 427 | 0.0 % |
| `2020-06` | 450 | 0.0 % |
| `2020-07` | 503 | 0.0 % |
| `2020-08` | 404 | 0.0 % |
| `2020-09` | 408 | 0.0 % |
| `2020-10` | 490 | 0.0 % |
| `2020-11` | 413 | 0.0 % |
| `2020-12` | 442 | 0.0 % |
| `2021-01` | 459 | 0.0 % |
| `2021-02` | 439 | 0.0 % |
| `2021-03` | 519 | 0.0 % |
| `2021-04` | 473 | 0.0 % |
| `2021-05` | 445 | 0.0 % |
| `2021-06` | 426 | 0.0 % |
| `2021-07` | 435 | 0.0 % |
| `2021-08` | 380 | 0.0 % |
| `2021-09` | 418 | 0.0 % |
| `2021-10` | 459 | 0.0 % |
| `2021-11` | 401 | 0.0 % |
| `2021-12` | 408 | 0.0 % |
| `2022-01` | 431 | 0.0 % |
| `2022-02` | 410 | 0.0 % |
| `2022-03` | 468 | 0.0 % |
| `2022-04` | 398 | 0.0 % |
| `2022-05` | 384 | 0.0 % |
| `2022-06` | 428 | 0.0 % |
| `2022-07` | 409 | 0.0 % |
| `2022-08` | 394 | 0.0 % |
| `2022-09` | 395 | 0.0 % |
| `2022-10` | 398 | 0.0 % |
| `2022-11` | 379 | 0.0 % |
| `2022-12` | 349 | 0.0 % |
| `2023-01` | 344 | 0.0 % |
| `2023-02` | 344 | 0.0 % |
| `2023-03` | 396 | 0.0 % |
| `2023-04` | 340 | 0.0 % |
| `2023-05` | 397 | 0.0 % |
| `2023-06` | 359 | 0.0 % |
| `2023-07` | 352 | 0.0 % |
| `2023-08` | 339 | 0.0 % |
| `2023-09` | 404 | 0.0 % |
| `2023-10` | 374 | 0.0 % |
| `2023-11` | 366 | 0.0 % |
| `2023-12` | 326 | 0.0 % |
| `2024-01` | 357 | 0.0 % |
| `2024-02` | 330 | 0.0 % |
| `2024-03` | 371 | 0.0 % |
| `2024-04` | 361 | 0.0 % |
| `2024-05` | 347 | 0.0 % |
| `2024-06` | 313 | 0.0 % |
| `2024-07` | 365 | 0.0 % |
| `2024-08` | 345 | 0.3 % |
| `2024-09` | 353 | 0.0 % |
| `2024-10` | 352 | 0.0 % |
| `2024-11` | 343 | 0.0 % |
| `2024-12` | 378 | 0.0 % |
| `2025-01` | 470 | 0.0 % |
| `2025-02` | 454 | 0.0 % |
| `2025-03` | 525 | 0.0 % |
| `2025-04` | 579 | 0.0 % |
| `2025-05` | 459 | 0.0 % |
| `2025-06` | 366 | 0.0 % |
| `2025-07` | 419 | 0.0 % |
| `2025-08` | 400 | 0.0 % |
| `2025-09` | 439 | 0.0 % |
| `2025-10` | 445 | 0.0 % |
| `2025-11` | 353 | 0.0 % |
| `2025-12` | 359 | 0.0 % |

## 2. Documentos del FOMC por año (2014-12 a 2025-12, Datos REALES de `federalreserve.gov`)

### Comparación entre calendario descargado (`fomccalendars.htm` + `fomchistorical2014..2020.htm`) y lista inicial escrita a mano:
- **Actas (`FOMC_MINUTES`)**: **89 de 89 fechas coinciden al 100 %** entre la web oficial de la Reserva Federal y la lista escrita a mano (0 discrepancias).
- **Comunicados de decisión (`FOMC_DECISION`)**: los **91 comunicados** de la lista manual coinciden en fecha con la web oficial; la descarga de los calendarios oficiales identificó **1 comunicado extraordinario adicional** de política monetaria: la reunión no programada del **4 de octubre de 2019**, cuyo comunicado (`monetary20191011a.htm`, *Statement Regarding Monetary Policy Implementation*) se publicó el **`2019-10-11` a las `11:00 EDT`** (con actas integradas en las de la reunión del 29–30 de octubre de 2019). Se incorpora a la fuente de verdad, pasando de **91 a 92 comunicados** (**181 documentos FOMC** en total, todos descargados en `data/raw/fomc/`).
- *(Nota)*: en las páginas de calendario también aparecen 2 revisiones quinquenales del marco estratégico (`monetary20200827a.htm` y `monetary20250822a.htm`, *Statement on Longer-Run Goals and Monetary Policy Strategy*) y 2 notas de prensa operativas de líneas swap/FIMA Repo (`monetary20200319b.htm` y `monetary20200331a.htm`), que la propia Fed etiqueta como *Press Release* / *Longer-Run Goals* y no como comunicados de decisión de reunión.

| Año | `FOMC_DECISION` (real) | `FOMC_MINUTES` (real) | Total documentos FOMC (real) |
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
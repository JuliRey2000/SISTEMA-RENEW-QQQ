# Auditoría completa del proyecto y correcciones aplicadas

Fecha: 2026-11-23. Rama: `feat/datos-av-noticias` (cambios sin commitear en el árbol de trabajo).
Continúa la auditoría del 2026-10-24 (`../2026-10-24-auditoria-rama-datos-av-noticias.md`).

## Estado

| Comprobación | Antes | Después |
|---|---|---|
| `python -m pytest -q` | 150 en verde | **183 en verde** |
| `python -m src.train --config configs/smoke.yaml` | completa | completa (reentrena una vez: las huellas de caché cambiaron) |
| Etapas reales ejecutadas en local sin red de pago | — | universo `--sec-only`, corpus, alineación, informe FOMC/NYT |

No se ha llamado a Alpha Vantage ni a Databento. Sí se hicieron 4 peticiones gratuitas a la SEC para bajar los `companyfacts` de los CIK históricos.

## Cómo se hizo y qué alcance tiene

Doce auditores en paralelo (precios, universo y eventos, noticias de empresa, noticias macro, corpus y alineación, features, modelos, entrenamiento y evaluación, conformidad con las specs, tests, ejecución del runbook, calidad de los datos en disco), cada uno con verificación adversarial de sus hallazgos. La sesión alcanzó el límite de uso a mitad:

- **Entregaron 9 de 12 auditores**: 126 hallazgos (13 bloqueantes, 53 mayores, 60 menores). Están íntegros en `hallazgos-bloqueantes.md`, `hallazgos-mayores.md` y `hallazgos-menores.md`.
- **No entregaron**: calidad de tests y análisis estático, ejecución offline del runbook, calidad de los datos en disco. Tampoco se ejecutó el crítico de completitud.
- **Verificación adversarial**: solo se completó para 3 hallazgos de precios. El resto de lo corregido se comprobó al arreglarlo: cada corrección tiene un test que falla sin ella o una medición sobre los datos reales (se indica abajo). Los hallazgos no corregidos siguen **sin verificar por un segundo lector**.

## Corregido

### Lo que protegía el mes de pago de Alpha Vantage

| Id | Problema | Arreglo | Comprobación |
|---|---|---|---|
| B1 | `classify_response` buscaba frases de aviso en todo el JSON, incluidos los titulares: el 0,16 % de los artículos reales las contiene, así que una ventana de 1.000 artículos abortaba con ~80 % de probabilidad, siempre en el mismo sitio | Un JSON con `feed` es válido; solo se analizan `Note`, `Information` y `Error Message`; los límites de tasa se evalúan antes que "premium" | tests con titulares trampa y con los mensajes completos de límite |
| B1 | Las respuestas sin `feed` se guardaban como ventana hecha y vacía | Nunca se persisten; `Invalid inputs` se guarda como vacía **marcada** y aparece en el informe | test |
| M2 | Una ventana de un día con 1.000 artículos se guardaba truncada: con `sort=EARLIEST` se perdía la sesión de EE. UU. | La partición sigue dentro del día hasta el minuto; un minuto saturado se marca como truncado | test |
| — | Sin reintento ante errores de red; la API key salía en las trazas (`requests` incluye la URL) | Reintento con espera; errores con la key enmascarada (AV y NYT) | test |
| — | La sonda decía "coherente con D4" cuando la API no devolvía nada | Falla con "SONDA NO CONCLUYENTE"; añade el volumen de un día | test |
| — | El informe de la Fase 4 no daba lo que pide la spec para decidir si cancelar | Tabla ticker × mes, top 10 sin meses vacíos (con alias), llamadas acumuladas, ventanas vacías/truncadas, contraste de que `time_published` es UTC; código de salida 1 si falta un mes de un top 10 | tests |
| — | La descarga de noticias dependía de `U`, que excluía a META | Se descargan todos los símbolos candidatos; `U` se aplica al normalizar (`--normalize-only`) | — |
| B5 | El universo abortaba en el primer ticker sin serie (FB era la 7.ª llamada) y nunca escribía pesos | No se piden alias que ya no cotizan; un símbolo sin serie se anota y se sigue; si falta un megacap o hay límite de tasa, se aborta sin escribir | test + simulación de la etapa con los SEC reales |
| — | `download_range` cacheaba cualquier CSV: un mes equivocado o vacío quedaba para siempre | Solo se cachea si todas las filas son del mes pedido; el motivo y el texto de la API quedan en el informe; salida 1 si queda algo pendiente | test |
| — | `ohlcv_loader` rellenaba meses ausentes con velas planas sin fallar; la validación decía "0 sesiones faltantes" | Falla si faltan meses o hay sesiones sin ninguna vela real (`--allow-missing`); la validación cuenta las sesiones 100 % imputadas y da veredicto PASA/FALLA | tests |
| — | El respaldo "Databento" podía renombrar el parquet de AV como referencia (la validación comparaba AV consigo mismo) | Solo renombra si el `.meta.json` dice `databento` | — |
| — | El comando de la etapa 2 del README (`--intervals`) no existía | Añadido `--intervals 1min,30min,daily` | `--help` de los 12 CLIs |

### Fugas de información y datos incorrectos

| Id | Problema | Arreglo | Comprobación |
|---|---|---|---|
| B2 | Los 92 comunicados del FOMC tenían una frase de relleno; las actas, título de fórmula y la lista de asistentes como resumen; los HTML estaban doblemente codificados | Parser con `html.parser` de la stdlib; título = oración de la decisión; sin relleno (documento sin texto = sin fila, con aviso) | **181 de 181 documentos reales con texto**, 0 mojibake, 0 relleno |
| B3 | Acciones obsoletas (CMCSA de 2010, CHTR de 2016, REGN de 2012), META fuera del universo, PDD ×4 por el ADS, recuentos de sociedad pantalla | Dato más vigente entre varios conceptos, respaldo en la media ponderada, caducidad de 18 meses, mínimo de 1e6 acciones, razón ADS, CIK históricos (Google Inc., Broadcom Ltd, Avago, Walgreen Co.) | sobre los SEC reales: META, CMCSA, CHTR, REGN, GOOGL, AVGO y WBA con dato **133 de 133 meses**; CHTR 133,8 M en 2025 (antes 270,9 M) |
| B4 | `entity_weight` usaba el peso del mismo mes (cierre posterior al artículo) y un respaldo que promediaba el futuro | Peso del mes anterior, arrastre solo hacia delante, suelo si no hay peso previo | test de que cambiar los pesos de meses ≥ m no altera los artículos de m |
| nuevo | **NYT**: `pub_date` es la primera publicación y el titular es de la última versión. Titulares que enuncian el resultado del FOMC con `pub_date` 05:00 ET del mismo día. Medido por el auditor: el signo de los titulares de mercado predecía el retorno hasta el cierre de la misma sesión (t = 5,5) | Todo NYT como `time_known = 0` (D7 lo lleva a la sesión siguiente); `news.nyt.intraday_time: true` lo reactiva como ablación | corpus real reconstruido: **0 de 58.516** artículos NYT en una vela de su mismo día |
| nuevo | **FNSPID**: desde el 2023-12-11 los sellos están adelantados 1–31 días (1.174 artículos en el año de test 2023) | Corte en `2023-12-10` (config y código) | corpus real: 1.174 descartados |
| nuevo | **FNSPID**: las pocas horas que trae no son UTC (Benzinga: 8–10 h de adelanto) | Toda la fuente como solo-fecha | corpus real: 0 de 164.944 en una vela de su mismo día |
| nuevo | Columnas de noticias casi constantes llegaban al modelo con \|z\| de cientos (882 en test) y mRMR las prefería | No se ofrecen a mRMR las columnas con menos del 1 % de soporte en train; recorte a ±10 | test |
| nuevo | El top-k por vela desempataba por orden de archivo: AAPL y AMZN conservaban el 3–4 % de sus artículos, REGN el 90 % | Desempate por `entity_weight` y luego por hash del id | test con la entrada barajada |
| — | NYT: la palabra clave `fed` aceptaba "federal", "confederate", "briefed"; entraban obituarios, crucigramas y vídeos | Palabras completas; filtro por tipo de material | test |
| — | Duplicados por titular y día (otra URL) ocupaban huecos del top-k | Deduplicación en el corpus | corpus real: 2.337 eliminados |
| — | La calibración del solape comparaba FNSPID del día D con AV de D−1 | Fecha del sello para los artículos solo-fecha | test |

### Caché, reanudación y reproducibilidad

| Problema | Arreglo |
|---|---|
| Una ejecución interrumpida con otra configuración dejaba un checkpoint validado por el marcador `.done` anterior (reproducido por el auditor: un run "con GAN" reanudó los pesos de la ablación sin GAN) | El marcador se borra antes de reentrenar (modelo, GAN y `candle_mean_cls`) |
| La huella de caché no incluía el contenido de los embeddings ni la versión del código | Huella del contenido de los embeddings y `CACHE_VERSION` en todas las huellas |
| `embeddings` reanudaba comprobando solo el número de artículos: mismo `n` con otro texto devolvía los embeddings antiguos | Huella de ids, textos, modelo y `max_tokens` en `progress.json`; `--force` para recalcular |
| La inicialización del modelo dependía de si el GAN se había reanudado | `set_seed(train.seed + k)` antes de construir el modelo |
| La copia local de embeddings se reutilizaba solo por tamaño | También por fecha de modificación |

### Documentación y robustez

- **M1**: restaurados los docstrings y comentarios de causalidad de `hybrid.py`, `timegan.py`, `train.py`, `pipeline.py`, `embeddings.py`, `synthetic.py` y `news_features.py`.
- **README**: 7 pliegues 2019–2025 (decía 5 en 2022–2025), rutas y comandos reales, estimaciones de llamadas, lista de comprobaciones antes de pagar y antes de cancelar, qué fuentes aportan hora intradía.
- **Informes generados**: `reports/universe.md` y `reports/macro_news.md` ya no llevan cifras escritas a mano en el código; el texto de `news_overlap.md` deja de describir una normalización que no está conectada (M3).
- `corpus` falla si falta una entrada en vez de degradar en silencio (`--allow-missing`); `fnspid` usa el CSV de 22 GB que ya está en disco en vez de volver a bajarlo; todas las claves se leen también de los Secretos de Colab.

## Pendiente

### Decisiones que son tuyas

- **D-a (más visible ahora)**. Con FNSPID y NYT como solo-fecha, `company_in` está **vacío** hasta 2024 y `macro_in` solo tiene los 181 documentos del FOMC. Con Alpha Vantage, `company_in` y `known_frac_company_*` aparecen de golpe en 2024–2025, y ningún pliegue entrena con noticias de AV (el entrenamiento de cada pliegue acaba 7–14 meses antes de su test). Opciones: reducir AV a solo-fecha (régimen homogéneo, se pierde la hora intradía), quitar las features `known_frac_*` y el segmento `company_in`, o aceptar el cambio de régimen y declararlo.
- **D-b**. Confirmado en el CSV crudo: los huecos de megacaps son de FNSPID (AAPL sin artículos 2015–2019, MSFT hasta 2022; META, ISRG, HON y CELG con 0 filas). Falta decidir si se busca otra fuente para 2015–2021.
- **`switchover_date`**. Con el corte de FNSPID en 2023-12-10 quedan tres semanas sin noticias de empresa hasta el 2024-01-01. Moverlo a 2023-12-11 lo cubre con AV, pero toca la decisión D4.
- **mRMR sin umbral de relevancia** (8–9 de las 20 plazas van a columnas de ruido puro, según el auditor), **`ffd_logclose` desplazada** entre train y test, **`tau` del backtest h1** (la señal casi nunca se activa). Son cambios de metodología.

### Defectos conocidos sin corregir

- `gan/disc_score` no discrimina: con `disc_epochs = 5` da ~0,5 aunque las series sean claramente distintas. No usar esa métrica como prueba de calidad del GAN.
- `train/huber_*` incluye las muestras sintéticas ya ponderadas por `lambda_syn`: no es comparable con `val/huber_*`.
- `events.parquet` no lo consume ningún módulo; además tiene horas de resultados desplazadas 4–5 h para 29 de 37 entidades, 17 eventos CPI/PPI/NFP espurios y `known_since` = 1 de enero también para reuniones de emergencia. Corregir antes de usarlo como feature. Los CIK históricos añadidos al universo no se han llevado a `events.py`.
- Las ablaciones comparten `artifacts/fold{k}`: usar otro `data.root` (anotado en el README).
- `exploration.ipynb`: la tabla de publishers une ids de `news_all` con ids de `news_ndx`.
- `src/data/nasdaq100.py` es código muerto con 8 tickers duplicados.
- Las rutas que solo existen en GPU (AMP, GradScaler, penalización de gradiente con cuDNN desactivado) no se han ejecutado nunca: conviene un smoke en Colab antes de la corrida larga.
- Sin tests de los `main()` de los CLIs de datos.

### Sin comprobar contra la API real

Los textos exactos de los avisos de Alpha Vantage (límite por ráfaga con key premium, `Invalid inputs` para ventanas sin noticias) se escribieron de memoria. El código se comporta bien ante ellos, pero la primera llamada del mes de pago debe ser la sonda (`--probe`), y conviene revisar `reports/av_news.md` tras los primeros tickers.

## Datos regenerados en `data/processed/`

`news_company`, `news_macro`, `news_all`, `news_overlap` y `news_aligned` se reconstruyeron con las correcciones (sin Alpha Vantage ni pesos: `--allow-missing av,weights`). `news_all` tiene 223.644 artículos (164.944 FNSPID, 58.519 NYT, 181 FOMC). Los `article_id` cambiaron: cualquier embedding calculado antes ya no corresponde, y `embeddings` lo detecta y se niega a reanudar.

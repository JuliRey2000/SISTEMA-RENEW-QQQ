# Informe de Fase 7: Calibración del Empalme FNSPID–Alpha Vantage (`2022-03` a `2023-12`)

- **Artículos en solape (`fnspid`)**: **54,798**
- **Artículos en solape (`av`)**: **12,523**

## 1. Artículos por día por fuente

| Fuente | Media diaria | Mediana diaria | p90 diario |
|---|---|---|---|
| `fnspid` | 84.3 | 84.0 | 148.1 |
| `av` | 19.3 | 18.0 | 38.0 |

## 2. Correlación del sentimiento diario FinBERT (`p_pos - p_neg`)

- **Correlación diaria global FNSPID vs AV**: **0.0236**

| Ticker | Correlación diaria FinBERT |
|---|---|
| `AAPL` | 0.0525 |
| `ADBE` | 0.1892 |
| `AMAT` | 0.0406 |
| `AMD` | 0.0871 |
| `AMGN` | 0.0799 |
| `AMZN` | 0.0045 |
| `ASML` | 0.1630 |
| `BKNG` | 0.2518 |
| `CHTR` | -0.1545 |
| `CMCSA` | -0.0566 |
| `COST` | 0.0477 |
| `GILD` | 0.1990 |
| `GOOG` | 0.0107 |
| `INTC` | 0.0503 |
| `MSFT` | 0.0027 |
| `MU` | 0.2427 |
| `NVDA` | 0.0954 |
| `PDD` | -0.1025 |
| `PEP` | 0.0954 |
| `PYPL` | 0.1025 |
| `QCOM` | 0.1672 |
| `REGN` | -0.6298 |
| `SBUX` | 0.1754 |
| `TMUS` | 0.1150 |
| `TSLA` | 0.0408 |
| `TXN` | 0.1793 |
| `WBA` | 0.1356 |

## 3. Comparación de distribuciones de score (cuantiles)

| Cuantil | `fnspid` | `av` |
|---|---|---|
| `q05` | -0.9364 | -0.9319 |
| `q10` | -0.8082 | -0.8370 |
| `q25` | -0.0183 | -0.0158 |
| `q50` | 0.0334 | 0.0717 |
| `q75` | 0.1705 | 0.3409 |
| `q90` | 0.7359 | 0.7925 |
| `q95` | 0.8758 | 0.8852 |

## 4. Propuesta de normalización

Estas dos medidas son una **propuesta sin implementar en el pipeline de entrenamiento**; decidir con las cifras de arriba.

1. **Conteos (`n_*`)**: z-score rodante causal por fuente para absorber el cambio de tasa de cobertura entre FNSPID y Alpha Vantage en `switchover_date`. Existe `normalize_counts_by_regime` en `src/features/news_features.py` (ventana por defecto de 65 velas), pero `src/features/pipeline.py` no la llama.
2. **Scores de sentimiento (`p_pos - p_neg`)**: ambos corpus se codifican con el mismo FinBERT congelado; si los cuantiles del solape difieren, ajustar un mapeo monótono por cuantiles `AV -> FNSPID` estimado solo sobre el solape. No implementado.
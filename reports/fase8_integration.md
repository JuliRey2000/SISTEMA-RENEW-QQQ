# Informe de Fase 8: Integración Mínima con $S = 4$ Segmentos (`reports/fase8_integration.md`)

## Origen de las cifras (Reales vs Fixtures)

- **Verificación en FIXTURES / Bundle Sintético (`src/data/synthetic.py`, `configs/smoke.yaml`)**: los conteos de tests pasados y la ejecución end-to-end del modo smoke (`< 1 minuto` en CPU) provienen de **fixtures unitarios y del generador sintético en memoria** (`make_synthetic_bundle`), **no** del entrenamiento final con datos reales de Alpha Vantage.

## 1. Resumen de Cambios por Módulo

| Archivo | Cambio implementado |
|---|---|
| `src/features/dataset.py` | Definición de `SEGMENTS = ("company_in", "company_off", "macro_in", "macro_off")`. `build_article_index` devuelve `(art_idx, art_known, art_weight)` de forma `(N, 4, k_max)` usando `k` por segmento desde `cfg.news` y poblando `art_weight` con `entity_weight`. `compute_candle_mean_cls` devuelve `(N, S, d)`. `HybridDataset._text` hace `reshape` con `S` y expone `"text_weight"` en `__getitem__`. |
| `src/features/news_features.py` | Cálculo de las 16 features escalares para los 4 segmentos (`n_*`, `sent_mean_*`, `known_frac_*`, `sent_ewm_*`), donde `sent_mean_*` es la **media ponderada** por `entity_weight` del score FinBERT (`p_pos - p_neg`), e inclusión de `normalize_counts_by_regime` para normalizar conteos por régimen de fuente. |
| `src/models/text_branch.py` | `TextBranch` usa `seg_emb = nn.Embedding(S, d_model)` con `S = 4` por defecto. `ArticleAttentionPooling` añade `self.gamma = nn.Parameter(torch.zeros(1))` y suma `+ gamma * log(weight)` a los scores de atención antes del softmax enmascarado. |
| `src/models/hybrid.py` & `src/models/trainer.py` | `HybridModel` y `build_model` propagan `n_segments = 4` y `text_weight`; `INPUT_KEYS` en `trainer.py` actualizado a `("x_num", "text_emb", "text_mask", "text_known", "text_weight")`. |
| `src/models/timegan.py` | `CondProjector` instancia `nn.ModuleList` con una proyección lineal por cada uno de los `S` segmentos (`d_out = S * d_cond_proj + n_vol_bins`); `build_conditions` concatena las `S` medias `[CLS]` seguidas del one-hot de volatilidad. |
| `src/features/pipeline.py` & `src/train.py` | `prepare_fold` filtra `train_pos`, `val_pos` y `test_pos` respetando `ts_close >= data.sample_start` tras calentar indicadores y FFD desde `data.start`. Las huellas (`fingerprint`) de `candle_mean_cls`, `TimeGAN` y `model_best.pt` incluyen `news_k`, `S`, `text_mode`, `switchover_date` y `art_weight`. Con `test_symbol: null`, `prepare_test_asset_fold` no se ejecuta. |
| `src/data/synthetic.py` | `make_synthetic_bundle` genera las 4 combinaciones de categoría/segmento (`company_in`, `company_off`, `macro_in`, `macro_off`), `entity_weight` y artículos con `time_known = 0` verificados bajo la regla D7. |

## 2. Verificación TDD (sobre fixtures / datos sintéticos)

- `tests/test_dataset.py`: 5/5 tests en verde (`S = 4`, `art_weight`, `HybridDataset`).
- `tests/test_news_features.py`: 4/4 tests en verde (16 columnas, media ponderada por `entity_weight`, normalización por régimen, validación de cobertura `MIN_PROBS_COVERAGE`).
- `tests/test_text_branch.py`: 5/5 tests en verde (`gamma * log(weight)`, orden de tokens `S * m + seg` con `S = 4`).
- `tests/test_hybrid.py`: 6/6 tests en verde (flujo de gradiente completo incluyendo `gamma`, lecturas de compuerta).
- `tests/test_timegan.py`: 5/5 tests en verde (`CondProjector` y `build_conditions` con `S = 4`).
- `tests/test_trainer.py`: 2/2 tests en verde.
- `tests/test_pipeline.py`: 2/2 tests en verde (`make_synthetic_bundle` con D7 y `prepare_fold` con `data.sample_start`).
- `tests/test_train_smoke.py`: 6/6 tests en verde (ejecución completa en CPU < 1 minuto con bundle sintético y reanudación con huellas actualizadas).

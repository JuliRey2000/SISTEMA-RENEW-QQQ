# Validación de precios de QQQ (Alpha Vantage)

## 0. Veredicto
- `sesiones_completas`: **PASA**
- `imputadas_lt_0_5_pct`: **PASA**
- `corr_1m_vs_30m_gt_0_999`: **PASA**
- `diff_1m_vs_30m_lt_0_5_pb`: **PASA**
- `corr_av_vs_databento_gt_0_99`: **PASA**

## 1. Sesiones 2014–2025 frente al calendario NYSE
- Sesiones esperadas NYSE: **3018**
- Sesiones presentes: **3018** (faltantes: **0**)
- Sesiones faltantes o sin ninguna vela real: `ninguna`
- Velas totales: **39078** | Imputadas: **0** (**0.0000 %**)
- Sesiones con > 3 velas imputadas: `ninguna`

## 2. 30 min agregado desde 1 min vs 30 min directo de Alpha Vantage
- Correlación de retornos logarítmicos: **1.000000** (umbral > 0.999)
- Diferencia absoluta mediana de retornos: **0.0000 pb** (umbral < 0.5 pb)

## 3. Alpha Vantage vs `processed/qqq_30min_databento.parquet` (2018-05 a 2025-12)
- Correlación de retornos de 30 min: **0.999777** (umbral > 0.99)
- Volumen medio por vela 30 min (Alpha Vantage consolidado SIP): **2,521,739.7**
- Volumen medio por vela 30 min (Databento `XNAS.ITCH`): **679,847.4**
- Saltos de razón de precios fuera de fechas ex-dividendo: `ninguno`

## 4. Cierres diarios de 1 min vs `TIME_SERIES_DAILY_ADJUSTED`
- Diferencia relativa mediana de cierre diario ajustado: **1.0163 pb**

# Etapas de pago del runbook (README, etapas 1, 2, 3, 4 y 6) en orden estricto.
# Se detiene en la primera que termine con codigo distinto de 0; volver a lanzarlo
# reanuda donde quedó, porque cada descarga se cachea por mes y por ventana.
# Uso, desde la raíz del repo:  powershell -ExecutionPolicy Bypass -File scripts\correr_alpha_vantage.ps1

$ErrorActionPreference = "Stop"
$py = ".venv\Scripts\python.exe"
$cfg = "configs/default.yaml"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"

function Etapa([string]$nombre, [string[]]$argumentos) {
    Write-Host ""
    Write-Host "=== $nombre ===" -ForegroundColor Cyan
    & $py @argumentos
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FALLA en '$nombre' (codigo $LASTEXITCODE). Revisa el mensaje y el informe en reports/ antes de seguir." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Etapa "0. Clave de Alpha Vantage" @("-c", "from src.data.alphavantage import load_api_key; k = load_api_key(); print(f'Clave cargada ({len(k)} caracteres)')")
Etapa "1. Sonda AV News (4 llamadas)" @("-m", "src.data.av_news", "--config", $cfg, "--probe")
Etapa "2. Precios QQQ 2014-2025 (289 llamadas)" @("-m", "src.data.alphavantage", "--config", $cfg, "--intervals", "1min,30min,daily")
Etapa "3a. Rejilla RTH" @("-m", "src.data.ohlcv_loader", "--config", $cfg, "--source", "av_1m")
Etapa "3b. Validacion de precios" @("-m", "src.data.alphavantage", "--config", $cfg, "--validate")
Etapa "4. Universo y pesos (41 llamadas)" @("-m", "src.data.universe", "--config", $cfg)
Etapa "6. AV News 2022-03..2025-12 (horas)" @("-m", "src.data.av_news", "--config", $cfg)

Write-Host ""
Write-Host "Descargas de Alpha Vantage completas. Revisa reports/qqq_av_validation.md y reports/av_news.md antes de cancelar la suscripcion." -ForegroundColor Green

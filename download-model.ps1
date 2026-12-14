param([string]$Model = 'Qwen/Qwen2.5-0.5B-Instruct')
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (-not (Test-Path .venv/Scripts/python.exe)) { throw 'Ejecuta setup.ps1 primero.' }
    & .venv/Scripts/python.exe -m neuroscope.registry $Model
    if ($LASTEXITCODE) { throw 'La descarga no se completo.' }
} finally {
    Pop-Location
}

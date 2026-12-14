$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $env:PIP_CACHE_DIR = Join-Path $PSScriptRoot '.cache/pip'
    if (-not (Test-Path '.venv/Scripts/python.exe')) {
        & python -c "import sys; assert sys.version_info[:2] in [(3,11),(3,12)]"
        if ($LASTEXITCODE) { throw 'Python 3.11 o 3.12 es necesario.' }
        & python -m venv .venv
        if ($LASTEXITCODE) { throw 'Error al crear el entorno virtual.' }
    }
    & .venv/Scripts/python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE) { throw 'Error instalando PyTorch CPU.' }
    & .venv/Scripts/python.exe -m pip install -r requirements.txt
    if ($LASTEXITCODE) { throw 'Error instalando dependencias Python.' }
    & .venv/Scripts/python.exe -m pip check
    if ($LASTEXITCODE) { throw 'Dependencias Python incompatibles.' }
    & npm.cmd --prefix frontend ci --cache (Join-Path $PSScriptRoot '.cache/npm') --no-fund
    if ($LASTEXITCODE) { throw 'Error instalando dependencias Node.' }
    & npm.cmd --prefix frontend run build
    if ($LASTEXITCODE) { throw 'Error compilando el frontend.' }
    Write-Output 'NeuroScope listo. Siguiente paso: download-model.ps1.'
} finally {
    Pop-Location
}

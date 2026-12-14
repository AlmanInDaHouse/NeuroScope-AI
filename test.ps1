param([switch]$Real,[switch]$Browser)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & .venv/Scripts/python.exe -m pytest -m 'not pretrained'
    if ($LASTEXITCODE) { throw 'Fallo en las pruebas del backend.' }
    if ($Real) {
        & .venv/Scripts/python.exe -m pytest -m pretrained
        if ($LASTEXITCODE) { throw 'Fallo en la validacion preentrenada.' }
    }
    & npm.cmd --prefix frontend run build
    if ($LASTEXITCODE) { throw 'Fallo en la compilacion frontend.' }
    if ($Browser) {
        & npm.cmd --prefix frontend test
        if ($LASTEXITCODE) { throw 'Fallo en Playwright.' }
    }
} finally {
    Pop-Location
}

param([ValidateRange(1,32)][int]$Tokens = 12)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & .venv/Scripts/python.exe -m neuroscope.benchmark --tokens $Tokens
    if ($LASTEXITCODE) { throw 'Fallo en el benchmark.' }
} finally {
    Pop-Location
}

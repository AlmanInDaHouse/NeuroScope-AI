param([ValidateRange(1024,65535)][int]$Port = 8765, [switch]$Open)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $url = "http://127.0.0.1:$Port"
    $runDir = Join-Path $PSScriptRoot 'data/runtime'
    $statePath = Join-Path $runDir "server-$Port.json"
    if (-not (Test-Path .venv/Scripts/python.exe) -or -not (Test-Path frontend/dist/index.html)) {
        throw 'Ejecuta setup.ps1 primero.'
    }
    New-Item -ItemType Directory -Force $runDir | Out-Null
    $healthy = $null
    try { $healthy = Invoke-RestMethod "$url/api/status" -TimeoutSec 2 } catch {}
    if ($healthy) {
        if (-not (Test-Path $statePath)) { throw "El puerto $Port ya esta en uso." }
        $previous = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        if ($healthy.service -ne 'NeuroScope' -or $healthy.pid -ne $previous.pid) { throw "El puerto $Port ya esta en uso." }
    } else {
        $options = @{
            FilePath = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
            ArgumentList = "-m uvicorn neuroscope.api:app --host 127.0.0.1 --port $Port --ws-max-size 65536"
            WindowStyle = 'Hidden'
            WorkingDirectory = $PSScriptRoot
            RedirectStandardOutput = Join-Path $runDir "server-$Port.out.log"
            RedirectStandardError = Join-Path $runDir "server-$Port.err.log"
            PassThru = $true
        }
        $process = Start-Process @options
        for ($i = 0; $i -lt 100; $i++) {
            $process.Refresh()
            if ($process.HasExited) { throw "NeuroScope termino durante el arranque. Consulta data/runtime/server-$Port.err.log." }
            try { $healthy = Invoke-RestMethod "$url/api/status" -TimeoutSec 1 } catch {}
            if ($healthy) { break }
            Start-Sleep -Milliseconds 250
        }
        if ($healthy.service -ne 'NeuroScope') { throw "El servicio no responde en $url." }
        $actual = Get-Process -Id $healthy.pid
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($healthy.pid)"
        if ($actual.Id -ne $process.Id -and $owner.ParentProcessId -ne $process.Id) {
            throw 'El servidor que responde no pertenece al proceso arrancado.'
        }
        @{pid=$actual.Id; launcherPid=$process.Id; started=$actual.StartTime.ToUniversalTime().Ticks.ToString()} |
            ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding ASCII
    }
    Write-Output "NeuroScope: $url"
    if ($Open) { Start-Process $url }
} finally {
    Pop-Location
}

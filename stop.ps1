param([ValidateRange(1024,65535)][int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$file = Join-Path $PSScriptRoot "data/runtime/server-$Port.json"
if (-not (Test-Path -LiteralPath $file)) { Write-Output 'No hay un proceso gestionado en ese puerto.'; return }
$meta = Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
$process = Get-Process -Id $meta.pid -ErrorAction SilentlyContinue
if ($process -and $process.StartTime.ToUniversalTime().Ticks.ToString() -eq $meta.started) {
    $winProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$($meta.pid)"
    if ($winProcess.CommandLine -notmatch "uvicorn neuroscope\.api:app --host 127\.0\.0\.1 --port $Port(\s|$)") {
        throw 'La linea de comandos no corresponde al servicio gestionado.'
    }
    $serviceUrl = "http://127.0.0.1:$Port"
    try {
        $status = Invoke-RestMethod "$serviceUrl/api/status" -TimeoutSec 2
        if ($status.run -and $status.pid -eq $meta.pid) {
            Invoke-RestMethod "$serviceUrl/api/runs/$($status.run)/stop" -Method Post -TimeoutSec 2 | Out-Null
            for ($i = 0; $i -lt 20; $i++) {
                Start-Sleep -Milliseconds 250
                $status = Invoke-RestMethod "$serviceUrl/api/status" -TimeoutSec 2
                if (-not $status.run) { break }
            }
        }
    } catch { Write-Verbose $_ }
    Stop-Process -InputObject $process
    Wait-Process -InputObject $process -Timeout 5 -ErrorAction SilentlyContinue
}
Remove-Item -LiteralPath $file
Write-Output 'NeuroScope detenido.'

$ErrorActionPreference = 'Stop'
$os = Get-CimInstance Win32_OperatingSystem
$drive = Get-PSDrive (Get-Item $PSScriptRoot).PSDrive.Name
[ordered]@{
    workspace = $PSScriptRoot
    windows = "$($os.Caption) $($os.Version)"
    ramGiB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
    availableGiB = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    freeDiskGiB = [math]::Round($drive.Free / 1GB, 2)
    cpu = @(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors)
    gpu = @(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion)
    npu = @(Get-PnpDevice -Class ComputeAccelerator -PresentOnly -ErrorAction SilentlyContinue | ForEach-Object {
        $version = Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_DriverVersion -ErrorAction SilentlyContinue
        @{name=$_.FriendlyName; status=$_.Status; driver=$version.Data}
    })
    tools = @(Get-Command python,py,node,npm.cmd,git,rg -ErrorAction SilentlyContinue | Select-Object Name,Source)
} | ConvertTo-Json -Depth 5
& python --version
& node --version
& npm.cmd --version
& git --version
if (Test-Path (Join-Path $PSScriptRoot '.venv/Scripts/python.exe')) {
    & (Join-Path $PSScriptRoot '.venv/Scripts/python.exe') -c "import importlib.util,torch,transformers; print('Torch',torch.__version__,'Transformers',transformers.__version__,'CUDA',torch.cuda.is_available()); print({name:importlib.util.find_spec(name) is not None for name in ('onnxruntime','onnxruntime_genai','torch_directml')})"
    if ($LASTEXITCODE) { throw 'El runtime local no esta completo.' }
}

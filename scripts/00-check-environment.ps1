. "$PSScriptRoot\common.ps1"
Invoke-Step environment {
  Get-Location
  Get-PSDrive -PSProvider FileSystem | Format-Table
  Get-ChildItem $bin,$cuda | Format-Table Name,Length
  try {
    Get-CimInstance Win32_Processor | Format-Table Name,NumberOfCores,NumberOfLogicalProcessors
    Get-CimInstance Win32_PhysicalMemory | Format-Table Capacity,Speed,ConfiguredClockSpeed
    Get-CimInstance Win32_VideoController | Format-Table Name,DriverVersion
  } catch {Write-Warning $_}
  if(Get-Command nvidia-smi -ErrorAction SilentlyContinue){nvidia-smi}
  foreach($tool in 'git','uv',$py){
    if(Get-Command $tool -ErrorAction SilentlyContinue){& $tool --version}else{Write-Warning "Missing $tool"}
  }
  if(Test-Path .venv\Scripts\hf.exe){.venv\Scripts\hf.exe version}
  Invoke-Checked "$bin\llama-server.exe" --list-devices
  foreach($tool in 'quantize','imatrix','bench'){
    $help=& "$bin\llama-$tool.exe" --help 2>&1
    if(!$help -or ($tool -eq 'quantize' -and !($help -match '--tensor-type '))){throw "$tool help unavailable"}
    $help
  }
}

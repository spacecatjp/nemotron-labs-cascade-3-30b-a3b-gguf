param([string]$ModelPath,[int]$Context=131072,[int]$CpuMoe=0,[int]$Port=8080)
. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\server.ps1"

if(!$ModelPath){
  $ModelPath="$out\Nemotron-Labs-Cascade3-Q4_0-Experts-Q8_0.gguf"
  if(Test-Path "$out\Nemotron-Labs-Cascade3-Q5_0-Experts-Q8_0.gguf"){$ModelPath="$out\Nemotron-Labs-Cascade3-Q5_0-Experts-Q8_0.gguf"}
}
Start-Cascade

param([string]$ModelPath,[int]$Context=65536,[int]$CpuMoe=0,[int]$Port=8080)
. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\server.ps1"

if(!$ModelPath){
  $ModelPath="$out\Nemotron-Labs-Cascade3-Q4_0-Experts-Q8_0.gguf"
  
}
Start-Cascade

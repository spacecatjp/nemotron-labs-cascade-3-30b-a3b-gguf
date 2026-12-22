param(
 [ValidateSet('Q3A','Q3B','Q3C')][string]$Kind='Q3B',
 [ValidateSet('CUDA','Vulkan','ROCm')][string]$Backend='CUDA',
 [string]$Device,[ValidateRange(1024,262144)][int]$Context=32768,
 [ValidateRange(1,65535)][int]$Port=8080
)
. "$PSScriptRoot\common.ps1"
if($Backend -ne 'CUDA'){$bin=$amd}
if(!$Device){$Device=if($Backend -eq 'ROCm'){'ROCm0'}else{"$Backend"+"0"}}
Invoke-Step server-q3 {
  $modelPath="$out\Nemotron-Labs-Cascade3-$Kind-Experts-Q8_0.gguf"
  if(!(Test-Path $modelPath)){throw "Missing $modelPath"}
  $exe="$bin\llama-server.exe"
  $devices=& $exe --list-devices 2>&1
  $devices | Out-Host
  if($LASTEXITCODE -or !($devices -match ("^\s*"+[regex]::Escape($Device)+":"))){throw "Check -Device against --list-devices"}
  Invoke-Checked $exe -m $modelPath --device $Device -ngl 99 --n-cpu-moe 0 --fit off -ot "token_embd.weight=$Device" -c $Context -np 1 -fa on -b 512 -ub 256 --jinja --host 127.0.0.1 --port $Port --alias cascade3 -lv 4 2>&1
}

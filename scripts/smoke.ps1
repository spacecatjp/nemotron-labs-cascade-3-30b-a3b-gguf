param([string]$ModelPath,[int]$Context=8192,[int]$CpuMoe=0,[switch]$RecordFailures)
. "$PSScriptRoot\common.ps1"
if(!$ModelPath){$ModelPath="$out\Nemotron-Labs-Cascade3-Q4_0-Experts-Q8_0.gguf"}
Invoke-Step smoke {
  $extra=@()
  if($RecordFailures){$extra+='--record-failures'}
  Invoke-Checked $py scripts\smoke.py "$bin\llama-server.exe" $ModelPath $Context $CpuMoe $stamp @extra 2>&1
}

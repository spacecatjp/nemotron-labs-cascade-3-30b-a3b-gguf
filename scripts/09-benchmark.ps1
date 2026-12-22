param([string]$ModelPath,[int[]]$Depth=@(0),[int]$Runs=3,[int]$CpuMoe=0,[switch]$Vulkan)
. "$PSScriptRoot\common.ps1"
if($Vulkan){$bin=$amd}
if(!$ModelPath){$ModelPath="$out\Nemotron-Labs-Cascade3-Q4_0-Experts-Q8_0.gguf"}
Invoke-Step benchmark {
  if(!(Test-Path $ModelPath)){throw "Missing $ModelPath"}
  $result="$root\benchmarks\bench-$stamp.jsonl"
  $errLog="$root\logs\bench-$stamp.stderr"
  & "$bin\llama-bench.exe" -m $ModelPath -ngl 99 --n-cpu-moe $CpuMoe -fa on -p 512 -n 128 -r $Runs -d ($Depth -join ',') -o jsonl 2> $errLog | Tee-Object -FilePath $result
  if($LASTEXITCODE -ne 0){throw "See $errLog"}
  $rows=@(Get-Content $result | ConvertFrom-Json)
  if($rows.Count -lt 2){throw 'Missing benchmark results'}
  $rows | Format-Table n_prompt,n_gen,n_depth,avg_ts,stddev_ts
}

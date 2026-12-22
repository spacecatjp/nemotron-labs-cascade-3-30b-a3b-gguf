param([ValidateSet('Q4_0','Q5_0','IQ4_NL','Q4_K_M','Q8_0','Q3A','Q3B','Q3C')][string[]]$Kinds=@('Q4_0','Q5_0','IQ4_NL'),
      [int]$CpuMoe=0,[ValidateSet('base','depth','smoke','quality')][string[]]$Phases=@('base','depth','smoke','quality'))
. "$PSScriptRoot\common.ps1"
$ErrorActionPreference='Stop'
$runId=$stamp
$index="$root\benchmarks\comparison-$runId.csv"
$corpus="$root\llama.cpp\gguf-py\gguf\gguf_reader.py"
function Measure-Phase($phase,[scriptblock]$work) {
  $tag="$runId-$variant-$phase"
  $csv="$root\benchmarks\vram-$tag.csv"
  $pre=@(1..5 | ForEach-Object {
    [int](nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
    Start-Sleep -Milliseconds 100
  })
  $baseline=($pre | Sort-Object)[2]
  $sampler=Start-Process -FilePath (Get-Command nvidia-smi.exe).Source -ArgumentList @('-i','0','--query-gpu=timestamp,memory.used,utilization.gpu','--format=csv,noheader,nounits','-lms','100') -WindowStyle Hidden -RedirectStandardOutput $csv -PassThru
  $begin=Get-Date
  try {
    & $work
  } finally {
    if(!$sampler.HasExited){$sampler.Kill()}
    $sampler.WaitForExit()
    $sampler.Dispose()
  }
  $samples=Import-Csv -LiteralPath $csv -Header time,used,gpu | Where-Object {$_.used -match '^\s*\d+$'} | ForEach-Object {[int]$_.used}
  if(!$samples){throw "No VRAM samples: $csv"}
  $peak=($samples | Measure-Object -Maximum).Maximum
  $prefix=if($phase -in 'base','depth'){'benchmark'}else{$phase}
  $log=Get-ChildItem "$root\logs\$prefix-*.log" | Where-Object LastWriteTime -ge $begin | Sort-Object LastWriteTime | Select-Object -Last 1
  if(!$log){throw "Missing $phase log"}
  $row=[pscustomobject]@{variant=$variant;phase=$phase;baseline=$baseline;peak=$peak;increase=$peak-$baseline;sampleCount=$samples.Count;log=$log.Name;vram=(Split-Path $csv -Leaf);cpu_moe=$CpuMoe}
  $row | Export-Csv -Path $index -Append
  $row | Format-List
}
Push-Location $root
try {
  Check-Space 1GB
  foreach($variant in $Kinds){
    $suffix=if($variant -in 'Q4_K_M','Q8_0'){$variant}else{"$variant-Experts-Q8_0"}
    $gguf="$out\Nemotron-Labs-Cascade3-$suffix.gguf"
    Test-Artifact $gguf $variant
    if('base' -in $Phases){Measure-Phase base { & "$PSScriptRoot\09-benchmark.ps1" -ModelPath $gguf -Runs 3 -CpuMoe $CpuMoe }}
    if('depth' -in $Phases){Measure-Phase depth { & "$PSScriptRoot\09-benchmark.ps1" -ModelPath $gguf -Depth 8192,16384,32768,65536,131072 -Runs 1 -CpuMoe $CpuMoe }}
    if('smoke' -in $Phases){Measure-Phase smoke { & "$PSScriptRoot\smoke.ps1" -ModelPath $gguf -Context 131072 -CpuMoe $CpuMoe -RecordFailures }}
    if('quality' -in $Phases){Measure-Phase quality { & "$PSScriptRoot\quality.ps1" -ModelPath $gguf -Corpus $corpus -Chunks 4 -TargetCpuMoe $CpuMoe }}
  }
} finally {Pop-Location}

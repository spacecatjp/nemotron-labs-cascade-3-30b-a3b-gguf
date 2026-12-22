param([Parameter(Mandatory)][string]$Corpus,[string]$ModelPath,[ValidateRange(1,1024)][int]$Chunks=4,[int]$CpuMoe=34,[int]$TargetCpuMoe=0)
. "$PSScriptRoot\common.ps1"
if(!$ModelPath){$ModelPath="$out\Nemotron-Labs-Cascade3-Q4_0-Experts-Q8_0.gguf"}
$Corpus=(Resolve-Path -LiteralPath $Corpus).Path
Invoke-Step quality {
  Check-Space (2GB+$Chunks*256MB)
  $digest=(Get-FileHash -LiteralPath $Corpus).Hash
  $base="$root\benchmarks\ref-$digest-$Chunks.kld"
  $exe="$bin\llama-perplexity.exe"
  $params=@('-c','512','-b','512','--chunks',$Chunks,'-ngl','99','-fa','on')
  if(!(Test-Path $base)){
    Test-Artifact $bf BF16
    $temp="$base.$stamp.partial"
    Invoke-Checked $exe -m $bf -f $Corpus @params --n-cpu-moe $CpuMoe --kl-divergence-base $temp 2>&1
    if((Get-Item $temp).Length -lt 1MB){throw 'Incomplete reference'}
    [IO.File]::Move($temp,$base)
  }
  if($TargetCpuMoe -gt 0){$params+=@('--n-cpu-moe',$TargetCpuMoe)}
  Invoke-Checked $exe -m $ModelPath -f $Corpus @params 2>&1
  Invoke-Checked $exe -m $ModelPath @params --kl-divergence-base $base --kl-divergence 2>&1
}

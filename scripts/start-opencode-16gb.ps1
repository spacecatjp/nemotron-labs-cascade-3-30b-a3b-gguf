param(
  [ValidateSet('G2','G3','G4')][string]$Kind='G3',
  [ValidateRange(1,65535)][int]$Port=8080,
  [ValidateSet(8192,16384,32768)][int]$Context=32768
)
. "$PSScriptRoot\common.ps1"
$file=@{G2='Nemotron-Labs-Cascade3-G2-IQ3_XXS-IQ4_NL-EmbQ5_0.gguf';G3='Nemotron-Labs-Cascade3-G3-Experts.gguf';G4='Nemotron-Labs-Cascade3-G4-kl_gain10-Experts.gguf'}[$Kind]
$path=Join-Path $out $file
if(!(Test-Path -LiteralPath $path)){throw "Missing $path"}
$oldPath=$env:Path
try {
    $env:Path="$bin;$cuda;$oldPath"
    & "$bin\llama-server.exe" -m $path -ngl 99 --n-cpu-moe 0 --fit off -ot token_embd.weight=CUDA0 -c $Context -np 1 -fa on -b 512 -ub 256 --jinja --host 127.0.0.1 --port $Port --alias cascade3 -lv 4
    if($LASTEXITCODE -ne 0){throw "llama-server exit $LASTEXITCODE"}
} finally {
    $env:Path=$oldPath
}

param([ValidateSet("E","G","G2","G3","G4","G4-kl_gain2","G4-kl_gain4","G4-kl_gain8","G4-kl_gain10")][string]$Kind,[switch]$IncludeBaselines)
. "$PSScriptRoot\common.ps1"
$env:Path="$bin;$cuda;$env:Path"
$file=if($Kind -eq "E"){"$out\Nemotron-Labs-Cascade3-E-Experts-Q8_0.gguf"}else{"$out\Nemotron-Labs-Cascade3-G-IQ3_XXS-IQ4_NL.gguf"}
if($Kind -eq "G2"){$file="$out\Nemotron-Labs-Cascade3-G2-IQ3_XXS-IQ4_NL-EmbQ5_0.gguf"}
if($Kind -eq "G3" -or $Kind -like "G4*"){$file="$out\Nemotron-Labs-Cascade3-$Kind-Experts.gguf"}
if(!(Test-Path $file)){throw "Missing model $file"}
& "$PSScriptRoot\quality.ps1" -Corpus "$root\llama.cpp\gguf-py\gguf\gguf_reader.py" -ModelPath $file | Out-Null
& "$PSScriptRoot\smoke.ps1" -ModelPath $file -Context 32768 -RecordFailures | Out-Null
Invoke-Checked $py scripts\test-q3-residency.py "$bin\llama-server.exe" "$Kind-$stamp" 32768 $Kind
$models=@($Kind)
if($IncludeBaselines){$models+=@('Q3A','IQ4_NL','BF16')}
Invoke-Checked $py scripts\eg-code.py "$bin\llama-server.exe" @models

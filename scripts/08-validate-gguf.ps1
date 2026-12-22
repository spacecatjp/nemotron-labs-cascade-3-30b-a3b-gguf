param([switch]$Hash)
. "$PSScriptRoot\common.ps1"
Invoke-Step validate {
  $files=@(Get-ChildItem $out -Filter 'Nemotron-Labs-Cascade3-*.gguf' | Where-Object Name -NotLike '*.partial.gguf')
  if(!$files.Count){throw 'No completed GGUF'}
  foreach($f in $files){
    Test-Artifact $f.FullName ($f.BaseName.Substring('Nemotron-Labs-Cascade3-'.Length).Split('-')[0])
    if($Hash){Get-FileHash $f.FullName | Format-List}
  }
}

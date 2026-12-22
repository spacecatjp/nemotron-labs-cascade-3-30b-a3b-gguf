. "$PSScriptRoot\common.ps1"
Invoke-Step download {
  $manifest=Get-Content scripts\shards.sha256
  if($manifest.Count -ne 13){throw 'Invalid manifest'}
  $names=@($manifest | ForEach-Object {($_ -split ' ')[0]})
  $names+=@('config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja','generation_config.json')
  $missing=@($names | Where-Object {!(Test-Path "$model\$_")})
  if($missing.Count){
    Check-Space (1GB+5GB*@($missing | Where-Object {$_ -like '*.safetensors'}).Count)
    Invoke-Checked .venv\Scripts\hf.exe download $repo @missing --revision $revision --local-dir $model 2>&1
  }
  foreach($line in $manifest){
    $name,$hash=$line -split ' '
    if((Get-FileHash "$model\$name").Hash -ne $hash){throw "SHA256 mismatch: $name"}
    Write-Host "Verified $name"
  }
  Invoke-Checked $py llama.cpp\convert_hf_to_gguf.py $model --outtype bf16 --outfile $bf --dry-run 2>&1
}

. "$PSScriptRoot\common.ps1"
Invoke-Step q3-study {
  $study="$root\benchmarks\q3-$stamp"
  [void][IO.Directory]::CreateDirectory($study)
  function Measure-QuantPlan($label,$quant,$rules){
    $opts=@('--dry-run','--imatrix',$matrix)
    foreach($rule in $rules){$opts+=@('--tensor-type',$rule)}
    if($rules){$opts+=@('--output-tensor-type','q8_0','--token-embedding-type','q8_0')}
    $lines=& "$bin\llama-quantize.exe" @opts $bf $quant 2>&1 | ForEach-Object { "$_" }
    $rc=$LASTEXITCODE
    $lines | Set-Content "$study\$label.log" -Encoding utf8
    if($rc){throw "Quantizer exit $rc ($label)"}
    $types=@($lines | ForEach-Object {
      if($_ -match 'ffn_(up|down)_exps\.weight.*MiB ->.*MiB \((\w+)\)'){$Matches[2]}
    })
    if($types.Count -ne 46){throw "Unexpected expert count $label"}
    $summary=($types | Group-Object | ForEach-Object {"$($_.Name) x$($_.Count)"}) -join ', '
    $size=$lines | Where-Object {$_ -match 'quant size +='} | Select-Object -Last 1
    if($size -notmatch '=\s*([\d.]+) MiB \(\s*([\d.]+) BPW'){throw "Size missing for $label"}
    $mib=[double]::Parse($Matches[1],[cultureinfo]::InvariantCulture)
    [pscustomobject]@{plan=$label;MiB=$mib;GiB=[math]::Round($mib/1024,3);BPW=$Matches[2];Experts=$summary;rules=$rules -join ';'}
  }
  $results=@(
    foreach($q in 'Q3_K_S','Q3_K_M','Q3_K_L','IQ3_XXS','IQ3_XS','IQ3_S','IQ3_M','Q2_0'){
      Measure-QuantPlan $q $q @()
    }
    $dense='ssm_|attn_|shexp=q8_0'
    Measure-QuantPlan up23 IQ4_NL @('ffn_up_exps=q2_0','ffn_down_exps=iq4_nl',$dense)
    Measure-QuantPlan down23 IQ4_NL @('ffn_down_exps=q2_0','ffn_up_exps=iq4_nl',$dense)
    foreach($n in 5,8){
      $layers=(@(24,27,29,22,31,20,34,17) | Select-Object -First $n) -join '|'
      Measure-QuantPlan "up23-down$n" IQ4_NL @('ffn_up_exps=q2_0',"^blk\.($layers)\.ffn_down_exps=q2_0",'ffn_down_exps=iq4_nl',$dense)
    }
    Measure-QuantPlan all2 Q2_0 @('ffn_(up|down)_exps=q2_0',$dense)
  )
  $results | Export-Csv "$study\sizes.csv"
  $results | Format-Table plan,GiB,BPW,Experts
  Write-Host $study
}

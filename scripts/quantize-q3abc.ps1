param([ValidateSet('Q3A','Q3B','Q3C')][string[]]$Kinds=@('Q3A','Q3B','Q3C'))
. "$PSScriptRoot\common.ps1"
Invoke-Step q3-build {
  Test-Artifact $bf BF16
  Test-Artifact $matrix matrix
  if((Get-FileHash $matrix).Hash -ne '3E12B6E60A31954943A986EC8F1CFF3D4C22D678B3E7909460B11E5509A3EC37'){throw 'Expected the original coding matrix'}
  foreach($plan in $Kinds){
    $watch=[Diagnostics.Stopwatch]::StartNew()
    Write-Artifact "$out\Nemotron-Labs-Cascade3-$plan-Experts-Q8_0.gguf" $plan 16GB {
      param($dest)
      $opts=@('--imatrix',$matrix,'--tensor-type','ffn_up_exps=q2_0')
      if($plan -ne 'Q3A'){
        $layers=if($plan -eq 'Q3B'){'24|27|29|22|31'}else{'24|27|29|22|31|20|34|17'}
        $opts+=@('--tensor-type',"^blk\.($layers)\.ffn_down_exps=q2_0")
      }
      $opts+=@('--tensor-type','ffn_down_exps=iq4_nl','--tensor-type','ssm_|attn_|shexp=q8_0','--output-tensor-type','q8_0','--token-embedding-type','q8_0')
      Write-Host "$plan $opts $bf $dest"
      Invoke-Checked "$bin\llama-quantize.exe" @opts $bf $dest IQ4_NL 12 2>&1
    }
    Write-Host "$plan elapsed $($watch.Elapsed)"
  }
}

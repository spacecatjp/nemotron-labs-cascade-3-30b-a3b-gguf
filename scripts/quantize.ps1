function Invoke-Quantization($kind) {
  Invoke-Step "quantize-$kind" {
    $mixed=$kind -in 'Q4_0','Q5_0','IQ4_NL'
    $suffix=if($mixed){"$kind-Experts-Q8_0"}else{$kind}
    $space=if($kind -eq 'Q8_0'){34GB}else{25GB}
    Write-Artifact "$out\Nemotron-Labs-Cascade3-$suffix.gguf" $kind $space {
      param($dest)
      Test-Artifact $bf BF16
      $options=@()
      if($kind -eq 'IQ4_NL'){
        Test-Artifact $matrix matrix
        $options+=@('--imatrix',$matrix)
      }
      if($mixed){
        $options+=@('--tensor-type',"ffn_(up|down)_exps=$($kind.ToLowerInvariant())",
          '--tensor-type','ssm_|attn_|shexp=q8_0','--output-tensor-type','q8_0','--token-embedding-type','q8_0')
      }
      Invoke-Checked "$bin\llama-quantize.exe" @options $bf $dest $kind 12 2>&1
    }
  }
}

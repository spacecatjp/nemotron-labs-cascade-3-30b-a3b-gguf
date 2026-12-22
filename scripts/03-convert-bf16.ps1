. "$PSScriptRoot\common.ps1"
Invoke-Step convert {
  Write-Artifact $bf BF16 62GB {
    param($dest)
    Invoke-Checked $py llama.cpp\convert_hf_to_gguf.py $model --outfile $dest --outtype bf16 2>&1
  }
}

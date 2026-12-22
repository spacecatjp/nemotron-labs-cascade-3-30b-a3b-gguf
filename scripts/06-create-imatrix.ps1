param([string]$Corpus="$PSScriptRoot\..\imatrix\calibration.txt",[int]$Chunks=128,[int]$CpuMoe=34)
. "$PSScriptRoot\common.ps1"
Invoke-Step imatrix {
  Write-Artifact $matrix matrix 2GB {
    param($dest)
    Test-Artifact $bf BF16
    if($Chunks -lt 1 -or !(Test-Path $Corpus)){throw 'Provide UTF-8 calibration text and positive Chunks'}
    Invoke-Checked $py -c "import sys,tokenizers; t=tokenizers.Tokenizer.from_file(sys.argv[1]); n=len(t.encode(open(sys.argv[2],encoding='utf-8-sig').read()).ids); print(n,'tokens'); sys.exit(int(n < int(sys.argv[3])*512))" "$model\tokenizer.json" $Corpus $Chunks
    Get-FileHash $Corpus | Format-List
    Invoke-Checked "$bin\llama-imatrix.exe" -m $bf -f $Corpus -o $dest --output-format gguf --chunks $Chunks -c 512 -b 512 -ngl 99 --n-cpu-moe $CpuMoe --load-mode none -fa on --no-ppl --output-frequency 16 2>&1
  }
}

param([int]$Chunks=128)
. "$PSScriptRoot\common.ps1"
Invoke-Step corpus {
  Invoke-Checked $py scripts\prepare-corpus.py --tokenizer "$model\tokenizer.json" --chunks $Chunks --php imatrix\php.txt --tsx imatrix\tsx.txt --python imatrix\python.txt --ja imatrix\ja.txt --en imatrix\en.txt
}

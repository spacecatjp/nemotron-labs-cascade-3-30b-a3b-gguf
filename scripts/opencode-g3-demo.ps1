param([string]$Prompt='')
$rootDir=Split-Path $PSScriptRoot
& "$rootDir\.venv\Scripts\python.exe" -X utf8 "$PSScriptRoot\opencode-g3-demo.py" $Prompt
if($LASTEXITCODE -ne 0){throw "OpenCode demo failed. Check benchmarks/oc-live/demo-logs."}

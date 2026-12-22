$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$root=Split-Path $PSScriptRoot
$repo='nvidia/Nemotron-Labs-Cascade-3-30B-A3B'
$revision='69f8b672dd1512d2c3025183798d2276ef400c52'
$model='D:\models\nvidia\Nemotron-Labs-Cascade-3-30B-A3B'
if(!(Test-Path $model)){$model="$root\models\cascade3"}
$bin='D:\src\llama-b13598-bin-win-cuda-13.5-x64'
$cuda='D:\src\cudart-llama-bin-win-cuda-13.5-x64'
$amd='D:\src\llama-vulkan'
$py="$root\.venv\Scripts\python.exe"
$out="$root\output"
$bf="$out\Nemotron-Labs-Cascade3-BF16.gguf"
$matrix="$root\imatrix\imatrix.gguf"
$stamp=Get-Date -Format yyyyMMdd-HHmmss-fff
function Check-Space($bytes){
  $free=[IO.DriveInfo]::new([IO.Path]::GetPathRoot($root)).AvailableFreeSpace
  Write-Host "Free bytes: $free"
  if($free -lt $bytes){throw "Required bytes: $bytes"}
}
function Invoke-Checked {
  $exe=$args[0]
  $params=@($args | Select-Object -Skip 1)
  & $exe @params
  if($LASTEXITCODE -ne 0){throw "$exe exit $LASTEXITCODE"}
}
function Invoke-Step($name,[scriptblock]$action){
  Push-Location $root
  $old=$env:Path
  $timer=[Diagnostics.Stopwatch]::StartNew()
  try {
    foreach($dir in 'logs','output','imatrix','benchmarks'){[void][IO.Directory]::CreateDirectory("$root\$dir")}
    Start-Transcript -Path "$root\logs\$name-$stamp.log" -NoClobber | Out-Null
    Check-Space 10MB
    $env:Path="$bin;$cuda;$old"
    if(Test-Path "$bin\llama-server.exe"){Invoke-Checked "$bin\llama-server.exe" --version 2>&1 | Out-Host}
    & $action | Out-Host
  } catch {Write-Host $_.Exception.Message; throw}
  finally {
    $env:Path=$old
    Pop-Location
    Write-Host "Elapsed $($timer.Elapsed)"
    Stop-Transcript -ErrorAction SilentlyContinue | Out-Null
  }
}
function Test-Artifact($file,$kind){
  Invoke-Checked $py "$PSScriptRoot\validate.py" $file $kind
}
function Write-Artifact($file,$kind,$space,[scriptblock]$build){
  if(Test-Path $file){Test-Artifact $file $kind; return}
  Check-Space $space
  $partial="$file.$stamp.partial.gguf"
  & $build $partial
  Test-Artifact $partial $kind
  [IO.File]::Move($partial,$file)
}

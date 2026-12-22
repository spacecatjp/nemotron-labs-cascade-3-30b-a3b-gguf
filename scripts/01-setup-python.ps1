. "$PSScriptRoot\common.ps1"
Invoke-Step setup {
  Check-Space 3GB
  if(!(Test-Path llama.cpp)){
    Invoke-Checked git clone --depth 1 --branch b13598 https://github.com/ggml-org/llama.cpp.git llama.cpp
  }
  if((git -C llama.cpp rev-parse HEAD) -ne 'a1798caa4710c4e0a59bdad63f2e8aae69e1b65f'){throw 'Expected llama.cpp b13598'}
  $oldCache=$env:UV_CACHE_DIR
  $oldInstall=$env:UV_PYTHON_INSTALL_DIR
  try {
    $env:UV_CACHE_DIR="$root\.uv-cache"
    $env:UV_PYTHON_INSTALL_DIR="$root\.python"
    if(!(Test-Path $py)){
      if(Test-Path .venv){throw 'Check incomplete .venv'}
      Invoke-Checked uv venv --python 3.11 .venv
    }
    $source=Get-Content .venv\Lib\site-packages\gguf-*.dist-info\direct_url.json -ErrorAction SilentlyContinue | ConvertFrom-Json
    $local=@()
    if($source.url -ne ([uri]"$root\llama.cpp\gguf-py").AbsoluteUri){$local+= '.\llama.cpp\gguf-py'}
    Invoke-Checked uv pip install --python $py -r scripts\requirements.lock @local 2>&1
    Invoke-Checked uv pip check --python $py
    Invoke-Checked $py --version
    Invoke-Checked .venv\Scripts\hf.exe version
  } finally {$env:UV_CACHE_DIR=$oldCache; $env:UV_PYTHON_INSTALL_DIR=$oldInstall}
}

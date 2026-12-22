function Start-Cascade {
  Invoke-Step server {
    if(!(Test-Path "$bin\llama-server.exe")){throw "Install matching backend in $bin"}
    if(!(Test-Path $ModelPath)){throw "Missing $ModelPath"}
    Invoke-Checked "$bin\llama-server.exe" -m $ModelPath -ngl 99 --n-cpu-moe $CpuMoe -c $Context -np 1 -fa on -b 512 -ub 256 --jinja --host 127.0.0.1 --port $Port --alias cascade3 2>&1
  }
}

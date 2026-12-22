. "$PSScriptRoot\common.ps1"
Invoke-Step sensitivity {
  Check-Space 24GB
  Invoke-Checked $py -u scripts\e-sensitivity.py $bin benchmarks\e-study 2>&1
}

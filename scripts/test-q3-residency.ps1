param([ValidateSet('Q3A','Q3B','Q3C')][string[]]$Kinds=@('Q3A','Q3B','Q3C'),[int[]]$Contexts=@(32768))
. "$PSScriptRoot\common.ps1"
Invoke-Step residency {
  Invoke-Checked $py scripts\test-q3-residency.py "$bin\llama-server.exe" $stamp ($Contexts -join ',') @Kinds 2>&1
}

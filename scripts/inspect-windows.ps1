# Fxiii initial inventory. Read-only with respect to existing MT4 and Fx_II.
$ErrorActionPreference = 'Stop'
$root = Join-Path $env:APPDATA 'MetaQuotes\Terminal'
$sourceBase = if ($env:FXII_HOME) { $env:FXII_HOME } else { $env:LOCALAPPDATA }
$source = Join-Path $sourceBase 'Fx_II'
$inventory = @()
if (Test-Path -LiteralPath $root) {
    $index = 0
    foreach ($d in Get-ChildItem -LiteralPath $root -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'MQL4\Experts') }) {
        $index++
        $experts = @(Get-ChildItem -LiteralPath (Join-Path $d.FullName 'MQL4\Experts') -File -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in '.mq4','.ex4' } | ForEach-Object {
            $magic = @()
            if ($_.Extension -eq '.mq4') {
                $magic = @(Select-String -LiteralPath $_.FullName -Pattern '(?i)\b(?:MagicNumber|Magic)\s*=\s*(\d+)' -AllMatches -ErrorAction SilentlyContinue | ForEach-Object { $_.Matches | ForEach-Object { $_.Groups[1].Value } })
            }
            [ordered]@{ file=$_.Name; magic_source_candidates=$magic }
        })
        # Saved profile evidence only, not proof of active charts. Do not disclose raw profile text.
        $profileDir = Join-Path $d.FullName 'profiles'
        $profileExperts=@()
        if (Test-Path -LiteralPath $profileDir) {
            $profileExperts=@(Get-ChildItem -LiteralPath $profileDir -Filter '*.chr' -File -Recurse -ErrorAction SilentlyContinue | ForEach-Object {
                $chart = $_
                $lines = @(Get-Content -LiteralPath $chart.FullName -ErrorAction SilentlyContinue)
                $inside=$false
                foreach ($line in $lines) {
                    if ($line.Trim() -eq '<expert>') { $inside=$true; continue }
                    if ($line.Trim() -eq '</expert>') { $inside=$false; continue }
                    if ($inside -and $line -match '^name=(.+)$') {
                        [ordered]@{ chart=$chart.Name; name=($Matches[1] -replace '^.*[\\/]','') }
                    }
                }
            })
        }
        $inventory += [ordered]@{ terminal_index=$index; installed_experts=$experts; saved_profile_experts=$profileExperts }
    }
}
$processes = @(Get-Process -Name terminal,terminal64 -ErrorAction SilentlyContinue | ForEach-Object { [ordered]@{ pid=$_.Id; start_utc=$_.StartTime.ToUniversalTime().ToString('o') } })
$dbs=@()
if (Test-Path -LiteralPath $source) {
    $dbs=@(Get-ChildItem -LiteralPath $source -Filter '*.sqlite3' -File | ForEach-Object { [ordered]@{ name=$_.Name; bytes=$_.Length; modified_utc=$_.LastWriteTimeUtc.ToString('o') } })
}
$report=[ordered]@{ type='FXIII_READ_ONLY_INITIAL_INVENTORY'; timestamp_utc=[datetime]::UtcNow.ToString('o'); processes=$processes; terminals=$inventory; source_db_directory_exists=(Test-Path -LiteralPath $source); databases=$dbs; note='Installed/profile evidence only; runtime magic values and active EA identities need confirmation.' }
$report | ConvertTo-Json -Depth 12
Write-Host 'FXIII_INVENTORY_COMPLETE'

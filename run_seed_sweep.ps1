<#
Re-run the confidence analyses for EVERY extra DistilBERT seed


For each seed found in reports\robustness\probs it runs
selective_prediction, temperature_scaling and hybrid_cascade with that seed's
DistilBERT probabilities (outputs in reports\robustness\seed_runs\seed<N>), then
prints one summary table (reported run + seeds, mean/SD/min/max) and redraws the
seed-stability figure. Finally it copies the results into robustness_send\ and
robustness_send.zip (a convenience bundle; both are git-ignored).

Usage (from the project root):
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
  .\run_seed_sweep.ps1
Optional: -LrMs / -BertMs for the latency estimate of the cascade.
#>
param(
    [double]$LrMs = -1,
    [double]$BertMs = -1
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Start-Transcript -Path "seed_sweep_log.txt" -Force | Out-Null

function Run-Step([string]$Title, [string[]]$PyArgs) {
    Write-Host ""
    Write-Host "=== $Title ==="
    & uv run python @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Title (exit code $LASTEXITCODE)" }
}

try {
    foreach ($f in @("src\eval\seed_sweep_summary.py", "src\eval\robust_common.py",
                     "src\eval\selective_prediction.py", "src\eval\temperature_scaling.py",
                     "src\eval\hybrid_cascade.py", "src\eval\seed_stability.py")) {
        if (-not (Test-Path $f)) { throw "Missing file: $f (run this script from the project root)" }
    }
    if (-not (Select-String -Path "src\eval\robust_common.py" -Pattern "add_common_args" -Quiet)) {
        throw "src\eval\robust_common.py is an old version (add_common_args is missing). Use the version from the repository."
    }

    $seeds = Get-ChildItem "reports\robustness\probs" -Filter "distilbert_seed*_ood.npy" |
             ForEach-Object { [int][regex]::Match($_.Name, "_seed(\d+)_").Groups[1].Value } | Sort-Object
    if (-not $seeds) { throw "No distilbert seed files in reports\robustness\probs" }
    Write-Host "DistilBERT seeds found: $($seeds -join ', ')"

    foreach ($s in $seeds) {
        Run-Step "seed $s - selective prediction" @("src/eval/selective_prediction.py", "--bert-seed", "$s")
        Run-Step "seed $s - temperature scaling"  @("src/eval/temperature_scaling.py", "--bert-seed", "$s")
        $hy = @("src/eval/hybrid_cascade.py", "--bert-seed", "$s")
        if ($LrMs -gt 0 -and $BertMs -gt 0) { $hy += @("--lr-ms", "$LrMs", "--bert-ms", "$BertMs") }
        Run-Step "seed $s - hybrid cascade" $hy
    }

    Run-Step "Summary over all runs" @("src/eval/seed_sweep_summary.py")
    Run-Step "Seed-stability figure" @("src/eval/seed_stability.py")

    # ---- collect everything to send ----
    $stage = "robustness_send"
    if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
    New-Item -ItemType Directory -Force $stage | Out-Null
    Copy-Item "reports\robustness\*.csv", "reports\robustness\*.png" $stage -Force
    Copy-Item "reports\robustness\seed_runs" (Join-Path $stage "seed_runs") -Recurse -Force
    Copy-Item "reports\robustness\probs\seed_results_*.csv" $stage -Force
    if (Test-Path "robustness_send.zip") { Remove-Item "robustness_send.zip" -Force }
    Compress-Archive -Path "$stage\*" -DestinationPath "robustness_send.zip" -Force
    if (-not (Test-Path "robustness_send.zip")) { throw "robustness_send.zip was not created" }
    Write-Host ""
    Write-Host "DONE."
}
catch {
    Write-Host ""
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
}
finally {
    Stop-Transcript | Out-Null
}
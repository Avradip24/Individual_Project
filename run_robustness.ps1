<#
SmartSpend - robustness experiments, one command (put this file in the project root).

What it does:
  1. unzips the Colab downloads (distilbert_seed*_results.zip, minilm_seed*_results.zip,
     or the *_all_seeds.zip files) from your Downloads folder into reports\robustness\probs
  2. runs seed_stability, selective_prediction, temperature_scaling, hybrid_cascade
  3. writes a full log (robustness_log.txt) and bundles all CSVs/PNGs into robustness_results.zip

Usage (from the project root):
  powershell -ExecutionPolicy Bypass -File .\run_robustness.ps1 -LrMs 0.1 -BertMs 12
Options:
  -LrMs / -BertMs   measured milliseconds per transaction (from reports\inference_cost);
                    omit both to skip the latency estimate
  -Downloads        folder with the Colab zips (default: your Downloads folder)
  -RunLrCheck       also run the optional Logistic Regression seed check (slow-ish, CPU)
#>
param(
    [double]$LrMs = -1,
    [double]$BertMs = -1,
    [string]$Downloads = "$HOME\Downloads",
    [switch]$RunLrCheck
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Start-Transcript -Path "robustness_log.txt" -Force | Out-Null

function Run-Step([string]$Title, [string[]]$PyArgs) {
    Write-Host ""
    Write-Host "=================================================================="
    Write-Host $Title
    Write-Host "=================================================================="
    & uv run python @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Title (exit code $LASTEXITCODE)" }
}

try {
    # ---- checks ----
    foreach ($f in @("data\processed\test_ood.csv", "data\processed\test_in_distribution.csv",
                     "models\classical_v2\labels.json",
                     "reports\calibration\probs\logistic_regression_ood.npy",
                     "reports\calibration\probs\distilbert_finetuned_ood.npy",
                     "src\eval\seed_stability.py", "src\eval\selective_prediction.py",
                     "src\eval\temperature_scaling.py", "src\eval\hybrid_cascade.py")) {
        if (-not (Test-Path $f)) { throw "Missing file: $f (run from the project root and copy the new scripts first)" }
    }

    # ---- 1. unzip the Colab downloads ----
    $probs = "reports\robustness\probs"
    New-Item -ItemType Directory -Force $probs | Out-Null
    $zips = Get-ChildItem "$Downloads\*" -Include "distilbert_seed*_results.zip", "minilm_seed*_results.zip",
                                                    "distilbert_all_seeds.zip", "minilm_all_seeds.zip" |
            Sort-Object LastWriteTime
    if (-not $zips) { Write-Warning "No Colab zips found in $Downloads. Using whatever is already in $probs." }
    foreach ($z in $zips) {
        Write-Host "Unzipping $($z.Name)"
        Expand-Archive -Path $z.FullName -DestinationPath $probs -Force
    }
    Write-Host ""
    Write-Host "Seed files now in ${probs}:"
    foreach ($m in @("distilbert", "minilm")) {
        $seeds = Get-ChildItem $probs -Filter "${m}_seed*_ood.npy" |
                 ForEach-Object { [regex]::Match($_.Name, "_seed(\d+)_").Groups[1].Value } | Sort-Object { [int]$_ }
        Write-Host ("  {0}: seeds {1}" -f $m, ($seeds -join ", "))
    }
    foreach ($m in @("distilbert", "minilm")) {
        $csv = Join-Path $probs "seed_results_$m.csv"
        if (Test-Path $csv) { Write-Host ""; Write-Host "seed_results_$m.csv"; Get-Content $csv }
    }

    # ---- 2. analyses ----
    Run-Step "A. Seed stability" @("src/eval/seed_stability.py")
    Run-Step "B. Selective prediction (risk-coverage)" @("src/eval/selective_prediction.py")
    Run-Step "C. Temperature scaling" @("src/eval/temperature_scaling.py")
    $hy = @("src/eval/hybrid_cascade.py")
    if ($LrMs -gt 0 -and $BertMs -gt 0) { $hy += @("--lr-ms", "$LrMs", "--bert-ms", "$BertMs") }
    Run-Step "D. Hybrid cascade" $hy
    if ($RunLrCheck) {
        Run-Step "E. Logistic Regression seed check" @("src/eval/lr_seed_check.py", "--seeds", "42", "1", "2", "3", "4")
    }

    # ---- 3. bundle ----
    $files = @(Get-ChildItem "reports\robustness\*.csv", "reports\robustness\*.png" -ErrorAction SilentlyContinue)
    $seedCsvs = @(Get-ChildItem "reports\robustness\probs\seed_results_*.csv" -ErrorAction SilentlyContinue)
    Compress-Archive -Path (($files + $seedCsvs) | ForEach-Object { $_.FullName }) `
                     -DestinationPath "robustness_results.zip" -Force
    Write-Host ""
    Write-Host "DONE. Send me: robustness_results.zip and robustness_log.txt (both in the project root)."
}
catch {
    Write-Host ""
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Send me robustness_log.txt so I can see the full message."
}
finally {
    Stop-Transcript | Out-Null
}

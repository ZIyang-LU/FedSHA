param(
    [string]$Python = ".\.venv-rtx50\Scripts\python.exe",
    [string]$Datasets = "cora,citeseer",
    [string]$Hops = "1,2",
    [string]$Seeds = "1971,1972,1999,2025,3407",
    [int]$NumClients = 10,
    [double]$Beta = 0.1,
    [int]$VectorLength = 8192,
    [int]$TimingRepeats = 3,
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Continue"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$workRoot = Split-Path -Parent $scriptDir
$repoRoot = Split-Path -Parent $workRoot
Set-Location $repoRoot

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path (Join-Path $workRoot "results") "results_ckks"
}

& $Python (Join-Path $scriptDir "ckks_fedgraph_style_benchmark.py") `
    --datasets $Datasets `
    --hops $Hops `
    --seeds $Seeds `
    --num_clients $NumClients `
    --dirichlet_beta $Beta `
    --vector_length $VectorLength `
    --timing_repeats $TimingRepeats `
    --output_dir $OutputDir

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

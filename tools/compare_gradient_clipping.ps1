[CmdletBinding()]
param(
    [string]$Executable = "x64\Release\Minima.exe",
    [string]$CheckpointDirectory = "checkpoints",
    [string]$OutputDirectory = "",
    [int]$Steps = 2000,
    [int]$Threads = 8,
    [int]$MemoryBudgetGiB = 8,
    [int]$VocabSize = 2048,
    [int]$Dim = 128,
    [int]$Layers = 2,
    [int]$Heads = 4,
    [int]$FfnDim = 256,
    [int]$MaxSeq = 128,
    [int]$BatchSize = 4,
    [int]$SequenceLength = 128,
    [double[]]$ClipThresholds = @(1.0, 2.0),
    [string[]]$CorpusPaths = @(),
    [ValidateRange(1,64)][int]$AccumulationSteps = 1
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Resolve-RepoPath([string]$Path) {
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}

if ($Steps -lt 1 -or $Steps -gt 20000) {
    throw "Steps must be between 1 and 20000."
}
if ($ClipThresholds.Count -ne 2 -or $ClipThresholds[0] -eq $ClipThresholds[1]) {
    throw "Provide exactly two distinct clipping thresholds."
}
foreach ($threshold in $ClipThresholds) {
    if ($threshold -lt 0.0 -or $threshold -gt 1000.0) {
        throw "Each clipping threshold must be between 0 and 1000."
    }
}
if ($SequenceLength -gt $MaxSeq) {
    throw "SequenceLength cannot exceed MaxSeq."
}
if ($Heads -lt 1 -or ($Dim % $Heads) -ne 0 -or ($Dim / $Heads) -lt 2) {
    throw "Heads must divide Dim, and each head must have at least two dimensions."
}
if ($Threads -lt 0 -or $Threads -gt 256) {
    throw "Threads must be between 0 and 256."
}
if ($MemoryBudgetGiB -lt 0 -or $MemoryBudgetGiB -gt 64) {
    throw "MemoryBudgetGiB must be between 0 and 64."
}

$exePath = Resolve-RepoPath $Executable
$sourceCheckpointDirectory = Resolve-RepoPath $CheckpointDirectory
$sourceModel = Join-Path $sourceCheckpointDirectory "minima.model"
$sourceTokenizer = Join-Path $sourceCheckpointDirectory "minima.bpe"

if (!(Test-Path -LiteralPath $exePath -PathType Leaf)) {
    throw "Minima executable not found: $exePath"
}
if (!(Test-Path -LiteralPath $sourceModel -PathType Leaf)) {
    throw "Checkpoint not found: $sourceModel"
}
if (!(Test-Path -LiteralPath $sourceTokenizer -PathType Leaf)) {
    throw "Tokenizer not found: $sourceTokenizer"
}
if (!(Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python 3 is required for run comparison and held-out logic evaluation."
}

if ($CorpusPaths.Count -eq 0) {
    $dataDirectory = Join-Path $repoRoot "data"
    $defaultCorpusNames = @(
        "en.txt",
        "training-data-small.txt",
        "book_sample.txt",
        "cc_2023-06_sample.txt",
        "c4_sample.txt",
        "reddit.txt",
        "fiction_100mb.txt",
        "shard_00245.txt",
        "shard_00248.txt",
        "shard_00249.txt",
        "shard_00250.txt",
        "shard_00247.txt",
        "shard_00246.txt",
        "test.txt"
    )
    $CorpusPaths = @(
        $defaultCorpusNames | ForEach-Object { Join-Path $dataDirectory $_ }
    )
}
else {
    $CorpusPaths = @($CorpusPaths | ForEach-Object { Resolve-RepoPath $_ })
}
if ($CorpusPaths.Count -eq 0) {
    throw "No corpus files were configured. Pass -CorpusPaths explicitly."
}
foreach ($path in $CorpusPaths) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Corpus file not found: $path"
    }
}

if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $stamp = (Get-Date).ToString("yyyyMMdd_HHmmss")
    $outputPath = Join-Path $repoRoot "artifacts\gradient_clip_ab_$stamp"
}
else {
    $outputPath = Resolve-RepoPath $OutputDirectory
}
if (Test-Path -LiteralPath $outputPath) {
    throw "Output directory already exists; refusing to overwrite it: $outputPath"
}
[void](New-Item -ItemType Directory -Path $outputPath)

$sourceModelHash = (Get-FileHash -LiteralPath $sourceModel -Algorithm SHA256).Hash
$sourceTokenizerHash = (Get-FileHash -LiteralPath $sourceTokenizer -Algorithm SHA256).Hash
$corpusInventory = @(
    foreach ($path in $CorpusPaths) {
        $item = Get-Item -LiteralPath $path
        [ordered]@{
            path = $item.FullName
            bytes = $item.Length
            sha256 = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash
        }
    }
)

$experiment = [ordered]@{
    schema_version = 1
    created_utc = (Get-Date).ToUniversalTime().ToString("o")
    source_checkpoint_sha256 = $sourceModelHash
    source_tokenizer_sha256 = $sourceTokenizerHash
    clip_thresholds = @($ClipThresholds)
    steps_per_arm = $Steps
    threads = $Threads
    memory_budget_gib = $MemoryBudgetGiB
    model = [ordered]@{
        vocab_size = $VocabSize
        dim = $Dim
        layers = $Layers
        heads = $Heads
        ffn_dim = $FfnDim
        max_seq = $MaxSeq
    }
    training = [ordered]@{
        batch_size = $BatchSize
        accumulation_steps = $AccumulationSteps
        sequence_length = $SequenceLength
        corpus_mix = "sqrt"
        log_interval = 500
        validation_batches = 8
        validation_interval = 500
        checkpoint_interval = 1000
        schedule_and_optimizer = "restored from the source checkpoint"
        rng = "restored independently from identical source checkpoints"
    }
    corpus_files = $corpusInventory
}
$configJson = $experiment | ConvertTo-Json -Depth 8
[System.IO.File]::WriteAllText(
    (Join-Path $outputPath "experiment_config.json"),
    $configJson,
    [System.Text.UTF8Encoding]::new($false)
)

$evaluationScript = Join-Path $repoRoot "tools\evaluate_logic.py"
$datasetPath = Join-Path $repoRoot "data\evaluation\logic.jsonl"
$metricsFiles = @()

foreach ($threshold in $ClipThresholds) {
    $clipText = $threshold.ToString("0.###", [System.Globalization.CultureInfo]::InvariantCulture)
    $clipLabel = $clipText.Replace(".", "p")
    $runDirectory = Join-Path $outputPath "clip_$clipLabel"
    $runCheckpointDirectory = Join-Path $runDirectory "checkpoints"
    [void](New-Item -ItemType Directory -Path $runCheckpointDirectory)

    # Each arm receives byte-identical model and tokenizer files. The source
    # checkpoint is never opened for writing.
    Copy-Item -LiteralPath $sourceModel -Destination (Join-Path $runCheckpointDirectory "minima.model")
    Copy-Item -LiteralPath $sourceTokenizer -Destination (Join-Path $runCheckpointDirectory "minima.bpe")

    $metricsPath = Join-Path $runDirectory "minima_metrics.csv"
    $metricsFiles += $metricsPath
    $trainingLog = Join-Path $runDirectory "training.log"

    $trainingArguments = @(
        "--resume", "--allow-training-change",
        "--steps", "$Steps",
        "--threads", "$Threads",
        "--memory-budget-gb", "$MemoryBudgetGiB",
        "--vocab-size", "$VocabSize",
        "--dim", "$Dim",
        "--layers", "$Layers",
        "--heads", "$Heads",
        "--ffn-dim", "$FfnDim",
        "--max-seq", "$MaxSeq",
        "--batch-size", "$BatchSize",
        "--accumulation-steps", "$AccumulationSteps",
        "--sequence-length", "$SequenceLength",
        "--grad-clip", $clipText,
        "--corpus-mix", "sqrt",
        "--log-interval", "500",
        "--validation-batches", "8",
        "--validation-interval", "500",
        "--checkpoint-interval", "1000",
        "--checkpoint-retention", "3",
        "--checkpoint-dir", $runCheckpointDirectory,
        "--metrics", $metricsPath
    ) + $CorpusPaths

    Write-Host ""
    Write-Host "=== Training arm: global gradient clip $clipText ==="
    Push-Location $runDirectory
    try {
        & $exePath @trainingArguments 2>&1 | Tee-Object -FilePath $trainingLog
        $trainingExitCode = $LASTEXITCODE
        if ($trainingExitCode -ne 0) {
            throw "Training arm clip=$clipText failed with exit code $trainingExitCode. See $trainingLog"
        }
    }
    finally {
        Pop-Location
    }

    $logicOutput = Join-Path $runDirectory "logic_results.jsonl"
    $logicLog = Join-Path $runDirectory "logic_evaluation.log"
    $evaluationArguments = @(
        $evaluationScript,
        "--exe", $exePath,
        "--workdir", $runDirectory,
        "--dataset", $datasetPath,
        "--output", $logicOutput,
        "--memory-budget-gb", "$MemoryBudgetGiB",
        "--vocab-size", "$VocabSize",
        "--dim", "$Dim",
        "--layers", "$Layers",
        "--heads", "$Heads",
        "--ffn-dim", "$FfnDim",
        "--max-seq", "$MaxSeq"
    )
    Write-Host "=== Held-out logic evaluation: clip $clipText ==="
    Push-Location $repoRoot
    try {
        & python @evaluationArguments 2>&1 | Tee-Object -FilePath $logicLog
        $evaluationExitCode = $LASTEXITCODE
        if ($evaluationExitCode -ne 0) {
            throw "Logic evaluation for clip=$clipText failed with exit code $evaluationExitCode. See $logicLog"
        }
    }
    finally {
        Pop-Location
    }
}

$comparisonPath = Join-Path $outputPath "comparison.csv"
$comparisonLog = Join-Path $outputPath "comparison.log"
$comparisonArguments = @(
    (Join-Path $repoRoot "tools\compare_runs.py")
) + $metricsFiles + @("--output", $comparisonPath)

Push-Location $repoRoot
try {
    & python @comparisonArguments 2>&1 | Tee-Object -FilePath $comparisonLog
    $comparisonExitCode = $LASTEXITCODE
    if ($comparisonExitCode -ne 0) {
        throw "Run comparison failed with exit code $comparisonExitCode. See $comparisonLog"
    }
}
finally {
    Pop-Location
}

if ((Get-FileHash -LiteralPath $sourceModel -Algorithm SHA256).Hash -ne $sourceModelHash -or
    (Get-FileHash -LiteralPath $sourceTokenizer -Algorithm SHA256).Hash -ne $sourceTokenizerHash) {
    throw "The source checkpoint or tokenizer changed during the experiment."
}

Write-Host ""
Write-Host "Gradient-clipping comparison complete."
Write-Host "Results: $outputPath"
Write-Host "Training comparison: $comparisonPath"
Write-Host "Review each arm's logic_results.jsonl and score it with data/evaluation/README.md."

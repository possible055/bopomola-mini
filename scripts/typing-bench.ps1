#requires -Version 7.0
param(
    [string]$A = '',
    [string]$B = '',
    [string]$Dataset = '',
    [string]$Sentences = '24',
    [int]$Rounds = 2,
    [string]$IntervalMs = '240,120',
    [long]$Seed = 1,
    [ValidateSet('chat', 'formal')]
    [string]$WritingMode = 'chat',
    [ValidateSet('off', 'fresh')]
    [string]$Learning,
    [string]$KitDir = '',
    [string]$OutDir = '',
    [string]$Factor = '',
    [switch]$SkipBuild,
    [switch]$KitOnly
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$factors = @($Factor -split '[, ]+' | Where-Object { $_ })
foreach ($name in $factors) {
    if ($name -notin 'cpu', 'method', 'threads', 'asset_mode', 'affinity', 'build', 'engine') { throw "Unknown -Factor: $name" }
}
$intervals = @($IntervalMs -split '[, ]+' | Where-Object { $_ } | ForEach-Object { [int]$_ } | Select-Object -Unique)
if (-not $intervals) { throw 'Empty -IntervalMs' }

$root = Split-Path -Parent $PSScriptRoot
$kit = if ($KitDir) { [IO.Path]::GetFullPath($KitDir, $PWD.Path) } else { Join-Path $root 'build\typing-bench\kit' }
$out = if ($OutDir) {
    [IO.Path]::GetFullPath($OutDir, $PWD.Path)
} else {
    Join-Path $root "build\typing-bench\results\$(Get-Date -Format 'yyyyMMdd-HHmmss')"
}
if (-not $Dataset) {
    $Dataset = Join-Path $root 'eval\bench\suite-v1\dev302.txt'
} else {
    $dsCandidates = @(
        (Join-Path $root "eval\bench\suite-v1\$Dataset.txt"),
        (Join-Path $root "eval\bench\suite-v2\$Dataset.txt"),
        ([IO.Path]::GetFullPath($Dataset, $PWD.Path))
    )
    $resolvedDs = $dsCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if ($resolvedDs) { $Dataset = $resolvedDs }
}

function Invoke-Checked([string]$Exe, [string[]]$CmdArgs) {
    Write-Host "> $Exe $($CmdArgs -join ' ')"
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE : $Exe"
    }
}

if (-not $SkipBuild) {
    $data = Join-Path $root 'dist\data'
    if (-not (Test-Path -LiteralPath $data -PathType Container)) {
        throw 'dist\data is missing. Run scripts\build.ps1 first.'
    }
    $target = Join-Path $root 'target\typing-bench'
    Push-Location $root
    try {
        Invoke-Checked 'cargo' @(
            'build', '--locked', '--release', '--target-dir', $target,
            '-p', 'bopomola-host', '-p', 'bopomola-tip', '-p', 'bopomola-typing-bench',
            '--features', 'bopomola-typing-bench/bench-identity'
        )
    } finally {
        Pop-Location
    }
    New-Item -ItemType Directory -Path $kit -Force | Out-Null
    foreach ($file in 'bopomola-mini-host.exe', 'bopomola_mini_tip.dll', 'typing-bench.exe') {
        Copy-Item -LiteralPath (Join-Path $target "release\$file") -Destination $kit -Force
    }
    $dnnl = Join-Path $root 'dist\dnnl.dll'
    if (Test-Path -LiteralPath $dnnl -PathType Leaf) {
        Copy-Item -LiteralPath $dnnl -Destination $kit -Force
    }
    robocopy $data (Join-Path $kit 'data') /E /NJH /NJS /NDL /NFL /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Copying $data failed with exit code $LASTEXITCODE" }
    Write-Host "[OK] Benchmark kit: $kit"
}
if ($KitOnly) { return }

foreach ($interval in $intervals) {
    $paceOut = Join-Path $out "${interval}ms"
    $runArgs = @(
        'run', '--dataset', $Dataset, '--sentences', $Sentences, '--rounds', $Rounds, '--interval-ms', $interval,
        '--seed', $Seed, '--profile', $WritingMode, '--out', $paceOut
    )
    if ($Learning) { $runArgs += @('--learning', $Learning) }
    if ($A) { $runArgs += @('--a', $A) }
    foreach ($spec in $B -split '\s*;\s*' | Where-Object { $_ }) { $runArgs += @('--b', $spec) }
    Invoke-Checked (Join-Path $kit 'typing-bench.exe') $runArgs
    $summaryArgs = @('-B', (Join-Path $PSScriptRoot 'analyze-trace.py'), '--typing', $paceOut)
    foreach ($name in $factors) { $summaryArgs += @('--factor', $name) }
    Invoke-Checked 'python' $summaryArgs
}
Write-Host "[OK] Results: $out"

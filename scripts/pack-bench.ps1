param(
    [string]$OutDir = "build\bench-kit",
    [string[]]$Datasets = @(),
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$root = Split-Path -Parent $PSScriptRoot
$outPath = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $root $OutDir }

function Invoke-Checked([string]$Exe, [string[]]$ArgsList) {
    Write-Host "[RUN]  $Exe $($ArgsList -join ' ')"
    & $Exe @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "$Exe failed with exit code $LASTEXITCODE"
    }
}

function Get-Sha256Lower([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

if (-not $SkipBuild) {
    Push-Location $root
    try {
        Invoke-Checked 'cargo' @(
            'build', '--locked', '--release',
            '-p', 'bopomola-engine',
            '--bin', 'shanjie-bench',
            '--features', 'bench-isa'
        )
    } finally {
        Pop-Location
    }
}

$benchExe = Join-Path $root 'target\release\shanjie-bench.exe'
if (-not (Test-Path -LiteralPath $benchExe -PathType Leaf)) {
    throw "Missing binary: $benchExe"
}

if (Test-Path -LiteralPath $outPath) {
    Remove-Item -LiteralPath $outPath -Recurse -Force
}
New-Item -ItemType Directory -Path $outPath -Force | Out-Null
$dstData = Join-Path $outPath 'data'
$dstDatasets = Join-Path $outPath 'datasets'
New-Item -ItemType Directory -Path $dstData, $dstDatasets -Force | Out-Null

Copy-Item -LiteralPath $benchExe -Destination (Join-Path $outPath 'shanjie-bench.exe') -Force

$distData = Join-Path $root 'dist\data'
$distSjlx = Join-Path $distData 'lexicon\lexicon-core.sjlx'
$distSjpi = Join-Path $distData 'lexicon\predidx-core.sjpi'
if ((Test-Path -LiteralPath $distSjlx -PathType Leaf) -and (Test-Path -LiteralPath $distSjpi -PathType Leaf)) {
    Write-Host "[COPY] Using precompiled dist\data"
    Copy-Item -LiteralPath (Join-Path $distData 'lexicon') -Destination (Join-Path $dstData 'lexicon') -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $distData 'lm') -Destination (Join-Path $dstData 'lm') -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $distData 'packs') -Destination (Join-Path $dstData 'packs') -Recurse -Force
} else {
    Write-Host "[WARN] dist\data precompiled indexes not found; copying repository data\ (text-path fallback)"
    $repoData = Join-Path $root 'data'
    Copy-Item -LiteralPath (Join-Path $repoData 'lexicon') -Destination (Join-Path $dstData 'lexicon') -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $repoData 'lm') -Destination (Join-Path $dstData 'lm') -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $repoData 'packs') -Destination (Join-Path $dstData 'packs') -Recurse -Force
}

$requiredLm = @('bigram.sjlm', 'classes.sjc', 'kn.sjkn', 'tinylm.sjtl', 'colloquial.sjlm')
foreach ($f in $requiredLm) {
    $p = Join-Path $dstData "lm\$f"
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
        throw "Missing required model file: $p (run scripts\fetch-models.ps1 first)"
    }
}

$dllCandidates = @(
    (Join-Path $root 'dist\dnnl.dll'),
    (Join-Path $root 'data\onednn\dnnl.dll')
)
$dllSrc = $dllCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if ($dllSrc) {
    Copy-Item -LiteralPath $dllSrc -Destination (Join-Path $outPath 'dnnl.dll') -Force
    Write-Host "[COPY] Bundled dnnl.dll from $dllSrc"
} else {
    Write-Host "[WARN] dnnl.dll not found; oneDNN backend will be skipped on target machines"
}

if ($Datasets.Count -eq 0) {
    $defaultSet = Join-Path $root 'eval\bench\suite-v1\dev302.txt'
    if (Test-Path -LiteralPath $defaultSet -PathType Leaf) {
        $Datasets = @($defaultSet)
    }
}

$bundledDatasets = @()
foreach ($ds in $Datasets) {
    $src = if ([System.IO.Path]::IsPathRooted($ds)) { $ds } else { Join-Path $root $ds }
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Dataset not found: $src"
    }
    $leaf = Split-Path -Leaf $src
    Copy-Item -LiteralPath $src -Destination (Join-Path $dstDatasets $leaf) -Force
    $bundledDatasets += "datasets/$leaf"
}

$runnerScript = @'
param(
    [ValidateSet('quick', 'full', 'isa')]
    [string]$Suite = 'full',
    [ValidateSet('speed', 'memory')]
    [string]$AssetMode = 'speed',
    [string]$Backends = 'onednn,rust,int8',
    [string]$Threads = '1,2',
    [string]$Affinity = '',
    [string]$Profile = 'chat',
    [string]$Pred = 'off',
    [string]$Sentences = '',
    [ValidateSet('each', 'final')]
    [string]$Rerank = 'each',
    [switch]$SkipMicro,
    [switch]$SkipReplay,
    [string]$OutDir = ''
)

$ErrorActionPreference = 'Stop'
$kitRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$manifestPath = Join-Path $kitRoot 'manifest.json'
if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw "Missing manifest.json in $kitRoot"
}

Write-Host "[CHECK] Verifying kit integrity..."
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
foreach ($entry in $manifest.files) {
    $full = Join-Path $kitRoot ($entry.path -replace '/', '\')
    if (-not (Test-Path -LiteralPath $full)) {
        throw "Missing kit file: $($entry.path)"
    }
    $got = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $entry.sha256) {
        throw "SHA-256 mismatch for $($entry.path): expected $($entry.sha256), got $got"
    }
}
Write-Host "[OK]    Verified $($manifest.files.Count) files."

$exe = Join-Path $kitRoot 'shanjie-bench.exe'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$targetOut = if ($OutDir) { $OutDir } else { Join-Path $kitRoot "results\$stamp" }

Write-Host "[PROBE] Detecting CPU topology and supported ISA paths..."
& $exe probe --data $kitRoot --out (Join-Path $targetOut 'probe.json')
if ($LASTEXITCODE -ne 0) { throw "probe failed with exit code $LASTEXITCODE" }

$argsList = @(
    'matrix',
    '--suite', $Suite,
    '--data', $kitRoot,
    '--asset-mode', $AssetMode,
    '--backends', $Backends,
    '--threads', $Threads,
    '--profile', $Profile,
    '--pred', $Pred,
    '--rerank', $Rerank,
    '--out-dir', $targetOut
)
if ($Sentences) { $argsList += @('--sentences', $Sentences) }
if ($Affinity) { $argsList += @('--affinity', $Affinity) }
if ($SkipMicro) { $argsList += '--skip-micro' }
if ($SkipReplay) { $argsList += '--skip-replay' }

if ($manifest.datasets.Count -gt 0) {
    foreach ($rel in $manifest.datasets) {
        $argsList += @('--dataset', (Join-Path $kitRoot ($rel -replace '/', '\')))
    }
} else {
    $argsList += @('--dataset', 'builtin-synth')
}

Write-Host "[RUN]   Running benchmark matrix ($Suite, mode=$AssetMode, backends=$Backends, threads=$Threads)..."
& $exe @argsList
if ($LASTEXITCODE -ne 0) { throw "matrix failed with exit code $LASTEXITCODE" }
Write-Host "[DONE]  Results saved under $targetOut"
'@

Set-Content -LiteralPath (Join-Path $outPath 'run-bench.ps1') -Value $runnerScript -Encoding utf8NoBOM

$gitRev = ''
try {
    $gitRev = (& git -C $root rev-parse --short HEAD 2>$null)
} catch {
    $gitRev = 'unknown'
}

$checkFiles = @('shanjie-bench.exe')
if (Test-Path -LiteralPath (Join-Path $outPath 'dnnl.dll') -PathType Leaf) {
    $checkFiles += 'dnnl.dll'
}
Get-ChildItem -LiteralPath $dstData -Recurse -File | ForEach-Object {
    $checkFiles += 'data' + $_.FullName.Substring((Get-Item -LiteralPath $dstData).FullName.Length).Replace('\', '/')
}
foreach ($ds in $bundledDatasets) {
    $checkFiles += $ds
}

$fileEntries = foreach ($rel in $checkFiles) {
    $full = Join-Path $outPath ($rel -replace '/', '\')
    [ordered]@{
        path   = $rel
        bytes  = (Get-Item -LiteralPath $full).Length
        sha256 = Get-Sha256Lower $full
    }
}

$manifestObj = [ordered]@{
    schema_version = 1
    git_rev        = $gitRev
    created_utc    = (Get-Date).ToUniversalTime().ToString('o')
    datasets       = $bundledDatasets
    files          = @($fileEntries)
}

$manifestJson = $manifestObj | ConvertTo-Json -Depth 5
Set-Content -LiteralPath (Join-Path $outPath 'manifest.json') -Value $manifestJson -Encoding utf8NoBOM

Write-Host "[OK]   Portable benchmark kit staged at $outPath ($($bundledDatasets.Count) dataset(s))"

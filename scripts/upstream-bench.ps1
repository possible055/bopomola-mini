#requires -Version 7.0
param(
    [string]$Version = 'v1.3.2',
    [string]$Repository = 'https://github.com/Nanako0129/BopoMola'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$root = Split-Path -Parent $PSScriptRoot
$bench = Join-Path $root 'apps\upstream-bench'
$work = Join-Path $root 'build\upstream'
$src = Join-Path $work 'src'
$kit = Join-Path $work 'kit'
$target = Join-Path $work 'target'
$models = Join-Path $root 'dist\data\lm'

function Invoke-Checked([string]$Exe, [string[]]$CmdArgs) {
    Write-Host "> $Exe $($CmdArgs -join ' ')"
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE : $Exe"
    }
}

if (-not (Test-Path -LiteralPath $src)) {
    Invoke-Checked 'git' @('-c', 'advice.detachedHead=false', 'clone', '-c', 'core.autocrlf=false', '--depth', '1', '--branch', $Version, $Repository, $src)
    Invoke-Checked 'git' @('-C', $src, 'apply', (Join-Path $bench 'typing-bench.patch'))
}
$tag = git -C $src describe --tags --exact-match
if ($tag -ne $Version) { throw "$src holds $tag, not $Version. Remove or rename build\upstream to build another version." }

# Upstream's own build flags. Without this, cargo would add the ones in this repository's .cargo\config.toml.
$env:RUSTFLAGS = '-C target-feature=+crt-static'
$env:UPSTREAM_VERSION = $Version
$release = @('build', '--release', '--locked', '--target-dir', $target)
Push-Location $root
try {
    $upstream = $release + @('--manifest-path', (Join-Path $src 'Cargo.toml'))
    Invoke-Checked 'cargo' ($upstream + @('-p', 'cli', '--bin', 'shanjie-eval'))
    Invoke-Checked 'cargo' ($upstream + @('-p', 'shanjie-host', '-p', 'shanjie-tip'))
    Invoke-Checked 'cargo' ($release + @('--manifest-path', (Join-Path $bench 'Cargo.toml')))
} finally {
    Pop-Location
    Remove-Item Env:RUSTFLAGS, Env:UPSTREAM_VERSION
}

# The files and folders that upstream's installer lays out.
$lexicon = Join-Path $kit 'data\lexicon'
$packs = Join-Path $kit 'data\packs'
$lm = Join-Path $kit 'data\lm'
New-Item -ItemType Directory -Path $lexicon, $packs, $lm -Force | Out-Null
$folders = @{ lexicon = $lexicon; pack = $packs }
foreach ($line in Get-Content -LiteralPath (Join-Path $src 'scripts\bundled-data.txt') | Where-Object { $_ -match '^\w' }) {
    $kind, $file = $line -split "`t"
    if ($folders.ContainsKey($kind)) {
        Copy-Item -LiteralPath (Join-Path $src $file) -Destination $folders[$kind] -Force
    }
}
foreach ($line in Get-Content -LiteralPath (Join-Path $src 'data\models.tsv') | Where-Object { $_ -match '^\w' }) {
    $name, $sha = ($line -split "`t")[0, 1]
    $model = Join-Path $models $name
    if ((Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash -ne $sha) {
        throw "$model is not the model that upstream $Version uses."
    }
    Copy-Item -LiteralPath $model -Destination $lm -Force
}
$eval = Join-Path $target 'release\shanjie-eval.exe'
$bigram = Join-Path $lm 'bigram.sjlm'
Invoke-Checked $eval @('lexbin', 'build', '--lexicon', (Join-Path $src 'data\lexicon'), '--out', (Join-Path $lexicon 'lexicon-core.sjlx'))
Invoke-Checked $eval @('engauto', 'build', '--lexicon', (Join-Path $src 'data\lexicon'), '--out', (Join-Path $lexicon 'english-auto.sjea'))
Invoke-Checked $eval @('predidx', 'build', '--lexicon', $lexicon, '--lm', $bigram, '--out', (Join-Path $lexicon 'predidx-core.sjpi'))
Invoke-Checked $eval @('lmidx', 'build', '--lm', $bigram, '--out', (Join-Path $lm 'bigram.sjli'))
foreach ($file in 'shanjie-host.exe', 'shanjie_tip.dll', 'upstream-bench.exe') {
    Copy-Item -LiteralPath (Join-Path $target "release\$file") -Destination $kit -Force
}
Write-Host "[OK] Upstream $Version kit: $kit"

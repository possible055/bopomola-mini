#requires -Version 7.0
param(
    [ValidateSet('v1.3.2', 'v1.4.0')]
    [string]$Version = 'v1.3.2',
    [string]$Repository = 'https://github.com/Nanako0129/BopoMola',
    [string]$OutDir = '',
    [switch]$LegacyData
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = Split-Path -Parent $PSScriptRoot
$bench = Join-Path $root 'apps\upstream-bench'
$work = Join-Path $root "build\upstream\$Version"
$src = Join-Path $work 'src'
$target = Join-Path $work 'target'
if ($LegacyData -and $Version -ne 'v1.4.0') { throw '-LegacyData requires v1.4.0' }
$dataVersion = if ($LegacyData) { 'v1.3.2' } else { $Version }
$dataSrc = Join-Path $root "build\upstream\$dataVersion\src"
$models = Join-Path $root "build\upstream\$dataVersion\models"
$kit = if ($OutDir) { [IO.Path]::GetFullPath($OutDir, $PWD.Path) } elseif ($LegacyData) {
    Join-Path $work 'legacy-kit'
} else { Join-Path $work 'kit' }
$legacy = $Version -eq 'v1.3.2'
$revision = if ($legacy) { 'cd5f349d96b30e0def9ac69c6afa4122bf16afb6' } else { 'fe5ddf80eddf117b8726e3607288f3bffa4b5871' }

function Invoke-Checked([string]$Exe, [string[]]$CmdArgs) {
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $($CmdArgs -join ' ')" }
}

function Get-Model([string]$Name, [string]$Expected, [string]$Tag) {
    $local = Join-Path $root "data\lm\$Name"
    if ((Test-Path -LiteralPath $local -PathType Leaf) -and (Get-FileHash -LiteralPath $local).Hash -eq $Expected) {
        return $local
    }
    $path = Join-Path $models $Name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        Write-Host "[GET] $Version $Name"
        $url = "https://github.com/Nanako0129/BopoMola/releases/download/$($Tag.ToLowerInvariant())/$Name"
        Invoke-WebRequest -Uri $url -OutFile $path
    }
    if ((Get-FileHash -LiteralPath $path).Hash -ne $Expected) { throw "Wrong $Version model: $path" }
    return $path
}

$patches = @((Join-Path $bench 'typing-bench.patch'), (Join-Path $bench 'no-learning.patch'))
if (-not (Test-Path -LiteralPath $src)) {
    Invoke-Checked git @('-c', 'advice.detachedHead=false', 'clone', '-c', 'core.autocrlf=false', '--depth', '1', '--branch', $Version, $Repository, $src)
}
if ((git -C $src rev-parse HEAD) -ne $revision) { throw "Unexpected $Version source revision in $src" }
if (-not (git -C $src status --porcelain)) {
    Invoke-Checked git (@('-C', $src, 'apply') + $patches)
}
Invoke-Checked git (@('-C', $src, 'apply', '--reverse', '--check') + $patches)
$edits = git -C $src diff --numstat HEAD
if ($LASTEXITCODE -or ($edits -join ';') -ne "3`t0`twindows/host/src/conn.rs;3`t3`twindows/proto/src/ids.rs;2`t2`twindows/tip/src/tip.rs") {
    throw "Expected only the benchmark patches in $src"
}
if (git -C $src ls-files --others --exclude-standard) { throw "Unexpected untracked files in $src" }

if ($LegacyData) {
    if (-not (Test-Path -LiteralPath $dataSrc) -or (git -C $dataSrc rev-parse HEAD) -ne 'cd5f349d96b30e0def9ac69c6afa4122bf16afb6') {
        throw 'Build upstream v1.3.2 before the v1.4.0 legacy data control.'
    }
    Invoke-Checked git @('-C', $dataSrc, 'diff', '--quiet', 'HEAD', '--', 'data', 'scripts/bundled-data.txt', 'LICENSES')
}
New-Item -ItemType Directory -Path $models -Force | Out-Null
$modelFiles = foreach ($line in Get-Content -LiteralPath (Join-Path $dataSrc 'data\models.tsv')) {
    $name, $sha, $description, $tag = $line -split '\t'
    Get-Model $name $sha $tag
}
$adapter = Join-Path $work 'adapter'
New-Item -ItemType Directory -Path $adapter -Force | Out-Null
$manifest = [IO.File]::ReadAllText((Join-Path $bench 'Cargo.toml'))
$manifest = $manifest.Replace('../../crates/', '../../../../crates/').Replace('../../build/upstream/src/core', '../src/core')
$manifest = $manifest.Replace('"src/main.rs"', '"../../../../apps/upstream-bench/src/main.rs"')
[IO.File]::WriteAllText((Join-Path $adapter 'Cargo.toml'), $manifest)
Copy-Item -LiteralPath (Join-Path $bench 'Cargo.lock') -Destination $adapter -Force

$previousFlags = $env:RUSTFLAGS
$env:RUSTFLAGS = '-C target-feature=+crt-static'
$release = @('build', '--release', '--locked', '--target-dir', $target)
Push-Location $root
try {
    $upstream = $release + @('--manifest-path', (Join-Path $src 'Cargo.toml'))
    Invoke-Checked cargo ($upstream + @('-p', 'cli', '--bin', 'shanjie-eval'))
    Invoke-Checked cargo ($upstream + @('-p', 'shanjie-host', '-p', 'shanjie-tip'))
    $adapterArgs = $release + @('--manifest-path', (Join-Path $adapter 'Cargo.toml'))
    if (-not $legacy) { $adapterArgs += @('--features', 'upstream-140') }
    Invoke-Checked cargo $adapterArgs
} finally {
    Pop-Location
    $env:RUSTFLAGS = $previousFlags
}

$lexicon = Join-Path $kit 'data\lexicon'
$packs = Join-Path $kit 'data\packs'
$lm = Join-Path $kit 'data\lm'
$opencc = Join-Path $kit 'data\opencc'
$licenses = Join-Path $kit 'LICENSES'
if (Test-Path -LiteralPath $kit) {
    $id = Join-Path $kit 'version.txt'
    if (-not (Test-Path -LiteralPath $id) -or (Get-Content -Raw -LiteralPath $id).Trim() -ne $dataVersion -or
        (Get-Content -Raw -LiteralPath (Join-Path $kit 'revision.txt')).Trim() -ne $revision) {
        throw "Use a new output directory for $Version"
    }
}
New-Item -ItemType Directory -Path $lexicon, $packs, $lm, $opencc, $licenses -Force | Out-Null
$folders = @{ lexicon = $lexicon; pack = $packs; license = $licenses }
foreach ($line in Get-Content -LiteralPath (Join-Path $dataSrc 'scripts\bundled-data.txt') | Where-Object { $_ -match '^\w' }) {
    $kind, $file = $line -split '\t'
    $path = Join-Path $dataSrc $file
    if ($file -eq 'data/lm/colloquial-attribution.tsv') {
        $sha = ((Get-Content -LiteralPath (Join-Path $dataSrc 'data\colloquial-attribution.tsv.sha256')) -split '\s+')[0]
        $path = Get-Model 'colloquial-attribution.tsv' $sha 'sj-cl-2-69k'
    }
    $dest = if ($LegacyData -and $file -eq 'data/lexicon/mcbpmf-data.txt') {
        Join-Path $lexicon 'bopomola-data.txt'
    } else { $folders[$kind] }
    Copy-Item -LiteralPath $path -Destination $dest -Force
}
Copy-Item -LiteralPath (Join-Path $src 'LICENSES\OpenCC-Apache-2.0.txt') -Destination $licenses -Force
foreach ($line in Get-Content -LiteralPath (Join-Path $src 'data\opencc\SHA256SUMS')) {
    $sha, $name = $line -split '\s+'
    $path = Join-Path $src "data\opencc\$name"
    if ((Get-FileHash -LiteralPath $path).Hash -ne $sha) { throw "Wrong OpenCC file: $name" }
    Copy-Item -LiteralPath $path -Destination $opencc -Force
}
Copy-Item -LiteralPath $modelFiles -Destination $lm -Force
Copy-Item -LiteralPath (Join-Path $dataSrc 'data\models.tsv') -Destination $kit -Force
$eval = Join-Path $target 'release\shanjie-eval.exe'
$bigram = Join-Path $lm 'bigram.sjlm'
Invoke-Checked $eval @('lexbin', 'build', '--lexicon', $lexicon, '--out', (Join-Path $lexicon 'lexicon-core.sjlx'))
Invoke-Checked $eval @('engauto', 'build', '--lexicon', $lexicon, '--out', (Join-Path $lexicon 'english-auto.sjea'))
Invoke-Checked $eval @('predidx', 'build', '--lexicon', $lexicon, '--lm', $bigram, '--out', (Join-Path $lexicon 'predidx-core.sjpi'))
if ($dataVersion -eq 'v1.3.2') {
    Invoke-Checked $eval @('lmidx', 'build', '--lm', $bigram, '--out', (Join-Path $lm 'bigram.sjli'))
}
if (-not $legacy) {
    Invoke-Checked $eval @('packimg', 'build', '--lexicon', $lexicon, '--packs', $packs, '--lm', $bigram, '--out', (Join-Path $lexicon 'packs-default.sjpk'))
}
$binaries = @('upstream-bench.exe')
if (-not $LegacyData) { $binaries += @('shanjie-host.exe', 'shanjie_tip.dll') }
foreach ($file in $binaries) {
    Copy-Item -LiteralPath (Join-Path $target "release\$file") -Destination $kit -Force
}
[IO.File]::WriteAllText((Join-Path $kit 'version.txt'), $dataVersion + [char]10)
[IO.File]::WriteAllText((Join-Path $kit 'revision.txt'), $revision + [char]10)
Write-Host "[OK] Upstream $Version with data $dataVersion : $kit"

#requires -Version 7.0
param(
    [switch]$SkipIndexes,
    [switch]$BinariesOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root 'dist'
$target = Join-Path $root 'target'

function Invoke-Checked([string]$Exe, [string[]]$CmdArgs) {
    Write-Host "> $Exe $($CmdArgs -join ' ')"
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE : $Exe $($CmdArgs -join ' ')"
    }
}

$previousBuildId = $env:SHANJIE_BUILD_ID
Push-Location $root
try {
    if (-not $previousBuildId -and -not $env:SHANJIE_VERSION) {
        $env:SHANJIE_BUILD_ID = [guid]::NewGuid().ToString('N')
    }
    Invoke-Checked 'cargo' @('build', '--locked', '--release', '-p', 'bopomola-host', '-p', 'bopomola-tip', '-p', 'bopomola-settings')
    if (-not $BinariesOnly) {
        Invoke-Checked 'cargo' @('build', '--locked', '--release', '-p', 'bopomola-engine', '--bin', 'shanjie-eval')
    }
    Invoke-Checked 'cargo' @('build', '--locked', '--release', '--target', 'i686-pc-windows-msvc', '-p', 'bopomola-tip')

    if (Test-Path -LiteralPath $dist) {
        Remove-Item -LiteralPath $dist -Recurse -Force
    }
    New-Item -ItemType Directory -Path $dist -Force | Out-Null

    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola-mini-host.exe') -Destination (Join-Path $dist 'bopomola-mini-host.exe') -Force
    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola_mini_tip.dll') -Destination (Join-Path $dist 'bopomola_mini_tip.dll') -Force
    Copy-Item -LiteralPath (Join-Path $target 'i686-pc-windows-msvc\release\bopomola_mini_tip.dll') -Destination (Join-Path $dist 'bopomola_mini_tip32.dll') -Force
    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola-mini-settings.exe') -Destination (Join-Path $dist 'bopomola-mini-settings.exe') -Force
    if ($BinariesOnly) { return }

    $distData = Join-Path $dist 'data'
    $distLex = Join-Path $distData 'lexicon'
    $distLm = Join-Path $distData 'lm'
    $distPacks = Join-Path $distData 'packs'
    New-Item -ItemType Directory -Path $distLex, $distLm, $distPacks -Force | Out-Null

    $lexSrc = Join-Path $root 'data\lexicon'
    $lexRequired = @(
        'mcbpmf-data.txt',
        'overlay-add.tsv',
        'sandhi-add.tsv',
        'names-add.tsv',
        'variant-order.tsv',
        'demote.tsv',
        'rerank-protect.tsv',
        'std-exempt.tsv'
    )
    foreach ($name in $lexRequired) {
        $src = Join-Path $lexSrc $name
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing required lexicon file: $src"
        }
        Copy-Item -LiteralPath $src -Destination (Join-Path $distLex $name) -Force
    }
    foreach ($name in @('word-boost.tsv', 'digits.tsv', 'english.tsv', 'mixed-words.tsv', 'english-next.tsv', 'lexicon-core.sjlx', 'predidx-core.sjpi')) {
        $src = Join-Path $lexSrc $name
        if (Test-Path -LiteralPath $src -PathType Leaf) {
            Copy-Item -LiteralPath $src -Destination (Join-Path $distLex $name) -Force
        }
    }

    $lmSrc = Join-Path $root 'data\lm'
    $lmRequired = @(
        'bigram.sjlm',
        'classes.sjc',
        'kn.sjkn',
        'trigram.sjt3',
        'trigram-chat.sjt3',
        'tinylm.sjtl',
        'colloquial.sjlm'
    )
    foreach ($name in $lmRequired) {
        $src = Join-Path $lmSrc $name
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing required model file: $src (run scripts\fetch-models.ps1 first)."
        }
        Copy-Item -LiteralPath $src -Destination (Join-Path $distLm $name) -Force
    }
    $lmIdxSrc = Join-Path $lmSrc 'bigram.sjli'
    if (Test-Path -LiteralPath $lmIdxSrc -PathType Leaf) {
        Copy-Item -LiteralPath $lmIdxSrc -Destination (Join-Path $distLm 'bigram.sjli') -Force
    }

    $packsSrc = Join-Path $root 'data\packs'
    foreach ($pack in @('acg', 'quotes', 'it', 'meme', 'beauty', 'medical', 'legal', 'astro', 'acgmeme')) {
        foreach ($suffix in @('-add.tsv', '-boost.tsv', '-protect.tsv')) {
            $name = "$pack$suffix"
            $src = Join-Path $packsSrc $name
            if (Test-Path -LiteralPath $src -PathType Leaf) {
                Copy-Item -LiteralPath $src -Destination (Join-Path $distPacks $name) -Force
            }
        }
    }

    $openccSrc = Join-Path $root 'data\opencc'
    if (Test-Path -LiteralPath $openccSrc -PathType Container) {
        $distOpencc = Join-Path $distData 'opencc'
        New-Item -ItemType Directory -Path $distOpencc -Force | Out-Null
        foreach ($name in @('TSCharacters.txt', 'TSPhrases.txt')) {
            $src = Join-Path $openccSrc $name
            if (Test-Path -LiteralPath $src -PathType Leaf) {
                Copy-Item -LiteralPath $src -Destination (Join-Path $distOpencc $name) -Force
            }
        }
    }
    if (Test-Path -LiteralPath (Join-Path $root 'LICENSE')) {
        Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination (Join-Path $dist 'LICENSE') -Force
    }
    if (Test-Path -LiteralPath (Join-Path $root 'LICENSES')) {
        Copy-Item -LiteralPath (Join-Path $root 'LICENSES') -Destination (Join-Path $dist 'LICENSES') -Recurse -Force
    }
    $colloqAttr = Join-Path $root 'data\lm\colloquial-attribution.tsv'
    if (-not (Test-Path -LiteralPath $colloqAttr -PathType Leaf)) {
        throw "Missing $colloqAttr (run scripts\fetch-models.ps1 first)."
    }
    $distLicenses = Join-Path $dist 'LICENSES'
    New-Item -ItemType Directory -Path $distLicenses -Force | Out-Null
    Copy-Item -LiteralPath $colloqAttr -Destination (Join-Path $distLicenses 'colloquial-attribution.tsv') -Force
    Invoke-Checked 'pwsh' @('-NoProfile', '-NonInteractive', '-File', (Join-Path $PSScriptRoot 'generate-rust-notices.ps1'), '-Out', (Join-Path $distLicenses 'THIRD-PARTY-RUST-NOTICES.txt'))

    if (-not $SkipIndexes) {
        $eval = Join-Path $target 'release\shanjie-eval.exe'
        $bigram = Join-Path $root 'data\lm\bigram.sjlm'
        if (-not (Test-Path -LiteralPath $bigram -PathType Leaf)) {
            throw "Missing $bigram (run scripts\fetch-models.ps1 first)."
        }

        $sjlxOut = Join-Path $distData 'lexicon\lexicon-core.sjlx'
        Invoke-Checked $eval @('lexbin', 'build', '--lexicon', (Join-Path $root 'data\lexicon'), '--out', $sjlxOut)

        $predSrc = Join-Path $target 'predidx-src-mini'
        if (Test-Path -LiteralPath $predSrc) { Remove-Item -LiteralPath $predSrc -Recurse -Force }
        Copy-Item -LiteralPath (Join-Path $root 'data\lexicon') -Destination $predSrc -Recurse -Force
        Copy-Item -LiteralPath $sjlxOut -Destination $predSrc -Force
        try {
            Invoke-Checked $eval @('predidx', 'build', '--lexicon', $predSrc, '--lm', $bigram, '--out', (Join-Path $distData 'lexicon\predidx-core.sjpi'))
        } finally {
            if (Test-Path -LiteralPath $predSrc) { Remove-Item -LiteralPath $predSrc -Recurse -Force }
        }

        Invoke-Checked $eval @('lmidx', 'build', '--lm', $bigram, '--out', (Join-Path $distData 'lm\bigram.sjli'))
    }

    Write-Host "Build complete -> $dist"
} finally {
    $env:SHANJIE_BUILD_ID = $previousBuildId
    Pop-Location
}

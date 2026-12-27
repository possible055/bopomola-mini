#requires -Version 7.0
param(
    [switch]$SkipIndexes,
    [switch]$BinariesOnly,
    [switch]$AllowExperimentalOneDnn
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root 'dist'
$target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root 'target' }
$expectedOneDnnVersion = '3.14.2'
$expectedOneDnnTarballSha256 = 'ed509c84b9d73bacabff00e6aaedbde570568e26dedb129030fee9c8c196f168'

function Invoke-Checked([string]$Exe, [string[]]$CmdArgs) {
    Write-Host "> $Exe $($CmdArgs -join ' ')"
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE : $Exe $($CmdArgs -join ' ')"
    }
}

Push-Location $root
try {
    $x64Packages = @('-p', 'bopomola-host', '-p', 'bopomola-tip', '-p', 'bopomola-settings')
    if (-not $BinariesOnly) {
        Invoke-Checked 'pwsh' @('-NoProfile', '-NonInteractive', '-File', (Join-Path $PSScriptRoot 'verify-checksums.ps1'))
        $x64Packages += @('-p', 'bopomola-engine')
    }
    Invoke-Checked 'cargo' (@('build', '--locked', '--release') + $x64Packages)
    Invoke-Checked 'cargo' @('build', '--locked', '--release', '--target', 'i686-pc-windows-msvc', '-p', 'bopomola-tip')

    if (Test-Path -LiteralPath $dist) {
        Remove-Item -LiteralPath $dist -Recurse -Force
    }
    New-Item -ItemType Directory -Path $dist -Force | Out-Null

    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola-mini-host.exe') -Destination (Join-Path $dist 'bopomola-mini-host.exe') -Force
    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola_mini_tip.dll') -Destination (Join-Path $dist 'bopomola_mini_tip.dll') -Force
    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola-mini-switch.exe') -Destination (Join-Path $dist 'bopomola-mini-switch.exe') -Force
    Copy-Item -LiteralPath (Join-Path $target 'i686-pc-windows-msvc\release\bopomola_mini_tip.dll') -Destination (Join-Path $dist 'bopomola_mini_tip32.dll') -Force
    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola-mini-settings.exe') -Destination (Join-Path $dist 'bopomola-mini-settings.exe') -Force
    if ($BinariesOnly) { return }

    $onednnSrc = Join-Path $root 'data\onednn\dnnl.dll'
    if (Test-Path -LiteralPath $onednnSrc -PathType Leaf) {
        $onednnSha = Join-Path $root 'data\onednn\dnnl.dll.sha256'
        $onednnProv = Join-Path $root 'data\onednn\dnnl.dll.provenance.json'
        if (-not (Test-Path -LiteralPath $onednnSha -PathType Leaf)) {
            throw "Missing $onednnSha for $onednnSrc (rebuild with scripts\build-onednn.ps1)."
        }
        if (-not (Test-Path -LiteralPath $onednnProv -PathType Leaf)) {
            throw "Missing $onednnProv for $onednnSrc (rebuild with scripts\build-onednn.ps1)."
        }
        $want = ((Get-Content -LiteralPath $onednnSha -Raw).Trim() -split '\s+')[0].ToLowerInvariant()
        $got = (Get-FileHash -LiteralPath $onednnSrc -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($got -ne $want) {
            throw "SHA-256 mismatch for $onednnSrc : expected $want, got $got"
        }
        $prov = Get-Content -LiteralPath $onednnProv -Raw | ConvertFrom-Json
        if (-not $prov.dll_sha256 -or $prov.dll_sha256.ToLowerInvariant() -ne $got) {
            throw "Provenance SHA-256 mismatch for $onednnSrc : provenance=$($prov.dll_sha256), actual=$got"
        }
        if ($prov.origin -eq 'source') {
            if ($prov.version -ne $expectedOneDnnVersion -or
                -not $prov.tarball_sha256 -or
                $prov.tarball_sha256.ToLowerInvariant() -ne $expectedOneDnnTarballSha256) {
                throw "oneDNN provenance version/tarball mismatch in $onednnProv"
            }
        } elseif ($prov.origin -eq 'local-experimental') {
            if ($env:SHANJIE_VERSION) {
                throw "Refusing to bundle experimental local oneDNN DLL in release build (SHANJIE_VERSION=$($env:SHANJIE_VERSION)). Run scripts\build-onednn.ps1 without -LocalDll."
            }
            if (-not $AllowExperimentalOneDnn) {
                throw "Refusing to bundle experimental local oneDNN DLL without -AllowExperimentalOneDnn (or rebuild from source via scripts\build-onednn.ps1)."
            }
        } else {
            throw "Unknown oneDNN provenance origin '$($prov.origin)' in $onednnProv"
        }
        Copy-Item -LiteralPath $onednnSrc -Destination (Join-Path $dist 'dnnl.dll') -Force
    } else {
        Write-Host "Note: $onednnSrc not found; host will use the built-in Rust fallback kernel (run scripts\build-onednn.ps1 to bundle oneDNN)."
    }

    $distData = Join-Path $dist 'data'
    $distLex = Join-Path $distData 'lexicon'
    $distLm = Join-Path $distData 'lm'
    $distPacks = Join-Path $distData 'packs'
    New-Item -ItemType Directory -Path $distLex, $distLm, $distPacks -Force | Out-Null

    $lexSrc = Join-Path $root 'data\lexicon'
    $lexRequired = @(
        'variant-order.tsv',
        'demote.tsv',
        'rerank-protect.tsv',
        'std-exempt.tsv'
    )
    if ($SkipIndexes) {
        $lexRequired = @(
            'mcbpmf-data.txt',
            'overlay-add.tsv',
            'sandhi-add.tsv',
            'names-add.tsv'
        ) + $lexRequired
    }
    foreach ($name in $lexRequired) {
        $src = Join-Path $lexSrc $name
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing required lexicon file: $src"
        }
        Copy-Item -LiteralPath $src -Destination (Join-Path $distLex $name) -Force
    }
    $lexOptional = @('word-boost.tsv', 'english.tsv', 'mixed-words.tsv', 'english-next.tsv')
    if ($SkipIndexes) {
        $lexOptional = @('digits.tsv') + $lexOptional + @('lexicon-core.sjlx', 'predidx-core.sjpi')
    }
    foreach ($name in $lexOptional) {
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
    if ($SkipIndexes) {
        $lmIdxSrc = Join-Path $lmSrc 'bigram.sjli'
        if (Test-Path -LiteralPath $lmIdxSrc -PathType Leaf) {
            Copy-Item -LiteralPath $lmIdxSrc -Destination (Join-Path $distLm 'bigram.sjli') -Force
        }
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
    $distOpencc = Join-Path $distData 'opencc'
    New-Item -ItemType Directory -Path $distOpencc -Force | Out-Null
    $openccFiles = @(
        'CJK_Compatibility_Ideographs.txt', 'TWVariantsRevPhrases.txt', 'TWVariantsRev.txt',
        'TSPhrases.txt', 'TSCharacters.txt', 'TWPhrasesRev.txt', 'STCharacters.txt'
    )
    foreach ($name in $openccFiles) {
        $src = Join-Path $openccSrc $name
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing required OpenCC table: $src"
        }
        Copy-Item -LiteralPath $src -Destination (Join-Path $distOpencc $name) -Force
    }
    $licenseSrc = Join-Path $root 'LICENSE'
    if (-not (Test-Path -LiteralPath $licenseSrc -PathType Leaf)) {
        throw "Missing required license file: $licenseSrc"
    }
    Copy-Item -LiteralPath $licenseSrc -Destination (Join-Path $dist 'LICENSE') -Force

    $licensesSrc = Join-Path $root 'LICENSES'
    if (-not (Test-Path -LiteralPath $licensesSrc -PathType Container)) {
        throw "Missing required LICENSES directory: $licensesSrc"
    }
    $distLicenses = Join-Path $dist 'LICENSES'
    New-Item -ItemType Directory -Path $distLicenses -Force | Out-Null
    Get-ChildItem -LiteralPath $licensesSrc -Force | Where-Object { $_.Name -ne 'upstream-rust' } | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $distLicenses $_.Name) -Recurse -Force
    }
    $colloqAttr = Join-Path $root 'data\lm\colloquial-attribution.tsv'
    if (-not (Test-Path -LiteralPath $colloqAttr -PathType Leaf)) {
        throw "Missing $colloqAttr (run scripts\fetch-models.ps1 first)."
    }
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
        if (Test-Path -LiteralPath (Join-Path $distLex 'english.tsv') -PathType Leaf) {
            Invoke-Checked $eval @('engauto', 'build', '--lexicon', $distLex, '--out', (Join-Path $distLex 'english-auto.sjea'))
        }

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
    Pop-Location
}

#requires -Version 7.0
param(
    [switch]$SkipIndexes,
    [switch]$BinariesOnly,
    [switch]$AllowExperimentalOneDnn
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root 'dist'
$target = Join-Path $root 'target'
$expectedOneDnnVersion = '3.14.2'
$expectedOneDnnTarballSha256 = 'ed509c84b9d73bacabff00e6aaedbde570568e26dedb129030fee9c8c196f168'

function Test-OneDnnPe([string]$DllPath) {
    $bytes = [IO.File]::ReadAllBytes($DllPath)
    if ($bytes.Length -lt 0x40 -or $bytes[0] -ne 0x4D -or $bytes[1] -ne 0x5A) {
        throw "Invalid PE DOS header in $DllPath"
    }
    $peOff = [BitConverter]::ToInt32($bytes, 0x3C)
    if ($peOff -lt 0 -or $peOff + 24 -gt $bytes.Length -or
        $bytes[$peOff] -ne 0x50 -or $bytes[$peOff + 1] -ne 0x45 -or $bytes[$peOff + 2] -ne 0 -or $bytes[$peOff + 3] -ne 0) {
        throw "Invalid PE signature in $DllPath"
    }
    $machine = [BitConverter]::ToUInt16($bytes, $peOff + 4)
    if ($machine -ne 0x8664) {
        throw ("Expected x64 PE machine (0x8664) in {0}, got 0x{1:X4}" -f $DllPath, $machine)
    }
    $numSec = [BitConverter]::ToUInt16($bytes, $peOff + 6)
    $optSize = [BitConverter]::ToUInt16($bytes, $peOff + 20)
    $optOff = $peOff + 24
    if ($optSize -lt 120 -or $optOff + $optSize -gt $bytes.Length) {
        throw "Truncated PE optional header in $DllPath"
    }
    $magic = [BitConverter]::ToUInt16($bytes, $optOff)
    if ($magic -ne 0x20B) {
        throw ("Expected PE32+ optional header (0x20B) in {0}, got 0x{1:X4}" -f $DllPath, $magic)
    }
    $expRva = [BitConverter]::ToUInt32($bytes, $optOff + 112)
    $expSize = [BitConverter]::ToUInt32($bytes, $optOff + 116)
    if ($expRva -eq 0 -or $expSize -eq 0) {
        throw "Missing PE export directory in $DllPath"
    }
    $secBase = $optOff + $optSize
    if ($secBase + $numSec * 40 -gt $bytes.Length) {
        throw "Truncated PE section table in $DllPath"
    }
    $sections = for ($i = 0; $i -lt $numSec; $i++) {
        $s = $secBase + $i * 40
        [pscustomobject]@{
            VA = [BitConverter]::ToUInt32($bytes, $s + 12)
            Span = [Math]::Max([BitConverter]::ToUInt32($bytes, $s + 8), [BitConverter]::ToUInt32($bytes, $s + 16))
            RawPtr = [BitConverter]::ToUInt32($bytes, $s + 20)
        }
    }
    $rvaToOff = {
        param([uint32]$rva)
        foreach ($sec in $sections) {
            if ($rva -ge $sec.VA -and $rva -lt ($sec.VA + $sec.Span)) {
                return [int]($sec.RawPtr + ($rva - $sec.VA))
            }
        }
        throw ("Unmapped RVA 0x{0:X8} in {1}" -f $rva, $DllPath)
    }
    $expOff = & $rvaToOff $expRva
    if ($expOff + 40 -gt $bytes.Length) {
        throw "Truncated PE export directory in $DllPath"
    }
    $numNames = [BitConverter]::ToUInt32($bytes, $expOff + 24)
    $namesRva = [BitConverter]::ToUInt32($bytes, $expOff + 32)
    $namesOff = & $rvaToOff $namesRva
    if ($namesOff + [int64]$numNames * 4 -gt $bytes.Length) {
        throw "Truncated PE export name table in $DllPath"
    }
    $found = $false
    for ($i = 0; $i -lt $numNames; $i++) {
        $nOff = & $rvaToOff ([BitConverter]::ToUInt32($bytes, $namesOff + $i * 4))
        $end = $nOff
        while ($end -lt $bytes.Length -and $bytes[$end] -ne 0) { $end++ }
        if ([Text.Encoding]::ASCII.GetString($bytes, $nOff, $end - $nOff) -eq 'dnnl_sgemm') {
            $found = $true
            break
        }
    }
    if (-not $found) {
        throw "Required export 'dnnl_sgemm' not found in $DllPath"
    }
}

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
        Test-OneDnnPe $onednnSrc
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
    $lexOptional = @('word-boost.tsv', 'english.tsv', 'mixed-words.tsv', 'english-next.tsv', 'lexicon-core.sjlx', 'predidx-core.sjpi')
    if ($SkipIndexes) {
        $lexOptional = @('digits.tsv') + $lexOptional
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

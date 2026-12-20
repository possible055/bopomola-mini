#requires -Version 7.0
<#
.SYNOPSIS
    Builds BopoMola Mini (x64 host, x64 + i686 TIP DLLs, Slint settings app, and precompiled data indexes) into dist\.
#>
param(
    [switch]$SkipIndexes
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

Push-Location $root
try {
    # 1. Build x64 release binaries (separate --bin so Cargo builds host, tip, and settings too).
    Invoke-Checked 'cargo' @('build', '--release', '-p', 'bopomola-host', '-p', 'bopomola-tip', '-p', 'bopomola-settings')
    Invoke-Checked 'cargo' @('build', '--release', '-p', 'bopomola-devtool', '--bin', 'shanjie-eval')

    # 2. Build 32-bit WOW64 TIP DLL (i686-pc-windows-msvc).
    Invoke-Checked 'cargo' @('build', '--release', '--target', 'i686-pc-windows-msvc', '-p', 'bopomola-tip')

    # 3. Stage binaries into dist\.
    if (Test-Path -LiteralPath $dist) {
        Remove-Item -LiteralPath $dist -Recurse -Force
    }
    New-Item -ItemType Directory -Path $dist -Force | Out-Null

    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola-mini-host.exe') -Destination (Join-Path $dist 'bopomola-mini-host.exe') -Force
    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola_mini_tip.dll') -Destination (Join-Path $dist 'bopomola_mini_tip.dll') -Force
    Copy-Item -LiteralPath (Join-Path $target 'i686-pc-windows-msvc\release\bopomola_mini_tip.dll') -Destination (Join-Path $dist 'bopomola_mini_tip32.dll') -Force
    Copy-Item -LiteralPath (Join-Path $target 'release\bopomola-mini-settings.exe') -Destination (Join-Path $dist 'bopomola-mini-settings.exe') -Force

    # 4. Copy data, packs, opencc, and licenses.
    $distData = Join-Path $dist 'data'
    New-Item -ItemType Directory -Path $distData -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $root 'data\lexicon') -Destination (Join-Path $distData 'lexicon') -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $root 'data\lm') -Destination (Join-Path $distData 'lm') -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $root 'data\packs') -Destination (Join-Path $distData 'packs') -Recurse -Force
    if (Test-Path -LiteralPath (Join-Path $root 'data\opencc')) {
        Copy-Item -LiteralPath (Join-Path $root 'data\opencc') -Destination (Join-Path $distData 'opencc') -Recurse -Force
    }
    if (Test-Path -LiteralPath (Join-Path $root 'LICENSE')) {
        Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination (Join-Path $dist 'LICENSE') -Force
    }
    if (Test-Path -LiteralPath (Join-Path $root 'LICENSES')) {
        Copy-Item -LiteralPath (Join-Path $root 'LICENSES') -Destination (Join-Path $dist 'LICENSES') -Recurse -Force
    }

    # 5. Build precompiled lexicon/prediction/LM indexes from verified data.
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
    Pop-Location
}

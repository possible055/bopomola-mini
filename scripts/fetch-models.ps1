#requires -Version 7.0
<#
.SYNOPSIS
    Downloads BopoMola model files listed in data\models.tsv and verifies SHA-256 checksums.
.DESCRIPTION
    Checks data\lm\<file> against data\models.tsv. Existing files with matching SHA-256 are skipped.
    Missing or mismatched files are downloaded from upstream GitHub Releases (or copied from -LocalDir).
#>
param(
    [string]$LocalDir = "",
    [string]$Repo = "Nanako0129/BopoMola"
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$manifest = Join-Path $root 'data\models.tsv'
$lmDir = Join-Path $root 'data\lm'

if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) {
    throw "Missing manifest: $manifest"
}
if (-not (Test-Path -LiteralPath $lmDir -PathType Container)) {
    New-Item -ItemType Directory -Path $lmDir -Force | Out-Null
}

function Get-Sha256Lower([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

$entries = Get-Content -LiteralPath $manifest | Where-Object { $_.Trim() -ne '' }
foreach ($line in $entries) {
    $parts = $line -split "`t"
    if ($parts.Count -ne 4) {
        throw "Malformed line in models.tsv: $line"
    }
    $file = $parts[0].Trim()
    if ($file -match '[/\\]' -or $file -eq '' -or $file -eq '.' -or $file -eq '..') {
        throw "Unsafe filename in models.tsv: $file"
    }
    $want = $parts[1].Trim().ToLowerInvariant()
    # Upstream's release tags are the model names in lower case (SJ-LM-7-9.7M -> sj-lm-7-9.7m).
    $tag  = $parts[3].Trim().ToLowerInvariant()
    $dst  = Join-Path $lmDir $file

    if ((Test-Path -LiteralPath $dst -PathType Leaf) -and ((Get-Sha256Lower $dst) -eq $want)) {
        Write-Host "[OK]   $file"
        continue
    }

    if ($LocalDir -ne '') {
        $src = Join-Path $LocalDir $file
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing local model file: $src"
        }
        Copy-Item -LiteralPath $src -Destination $dst -Force
    } else {
        $gh = Get-Command gh -ErrorAction SilentlyContinue
        if ($null -eq $gh) {
            throw "gh CLI not found. Install GitHub CLI or pass -LocalDir <path>."
        }
        Write-Host "[GET]  $file (release $tag)"
        & $gh.Source release download $tag --repo $Repo --pattern $file --dir $lmDir --clobber
        if ($LASTEXITCODE -ne 0) {
            throw "gh release download failed for $file ($tag)"
        }
    }

    $got = Get-Sha256Lower $dst
    if ($got -ne $want) {
        throw "SHA-256 mismatch for $file : expected $want, got $got"
    }
    Write-Host "[OK]   $file (verified)"
}
Write-Host "All model files verified."

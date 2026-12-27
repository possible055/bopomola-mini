#requires -Version 7.0
<#
.SYNOPSIS
    Verifies committed OpenCC checksums and data\models.tsv manifest format.
.DESCRIPTION
    1. Verifies every file listed in data\opencc\SHA256SUMS against its actual SHA-256 digest.
    2. Verifies every entry in data\models.tsv has 4 non-empty tab-separated fields, a safe unique filename, and a valid 64-hex SHA-256.
#>
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dataDir = Join-Path $root 'data'
$shaPattern = '^[0-9a-f]{64}$'
$errors = [Collections.Generic.List[string]]::new()

function Get-Sha256Lower([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

$openccDir = Join-Path $dataDir 'opencc'
$openccSums = Join-Path $openccDir 'SHA256SUMS'
$openccCount = 0
$requiredTables = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$requiredTables.UnionWith([string[]]@(
    'CJK_Compatibility_Ideographs.txt', 'STCharacters.txt', 'TSCharacters.txt', 'TSPhrases.txt',
    'TWPhrasesRev.txt', 'TWVariants.txt', 'TWVariantsRev.txt', 'TWVariantsRevPhrases.txt'
))
if (-not (Test-Path -LiteralPath $openccSums -PathType Leaf)) {
    $errors.Add("Missing $openccSums")
} else {
    $sumLines = @(Get-Content -LiteralPath $openccSums | Where-Object { $_.Trim() -ne '' })
    if ($sumLines.Count -eq 0) {
        $errors.Add("Empty checksum file: $openccSums")
    }
    foreach ($line in $sumLines) {
        if ($line -cnotmatch '^([0-9a-f]{64})  ([A-Za-z_]+\.txt)$') {
            $errors.Add("Malformed line in data/opencc/SHA256SUMS: $line")
            continue
        }
        $want = $Matches[1]
        $relName = $Matches[2]
        if (-not $requiredTables.Remove($relName)) {
            $errors.Add("Unexpected or duplicate OpenCC table in SHA256SUMS: $relName")
            continue
        }
        $target = Join-Path $openccDir $relName
        if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
            $errors.Add("Missing OpenCC data file referenced by SHA256SUMS: data/opencc/$relName")
            continue
        }
        $got = Get-Sha256Lower $target
        if ($got -ne $want) {
            $errors.Add("SHA-256 mismatch for data/opencc/$relName : expected $want, got $got")
        }
        $openccCount++
    }
    foreach ($missing in $requiredTables) {
        $errors.Add("Missing checksum for data/opencc/$missing")
    }
}

$manifest = Join-Path $dataDir 'models.tsv'
$seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) {
    $errors.Add("Missing $manifest")
} else {
    $entries = @(Get-Content -LiteralPath $manifest | Where-Object { $_.Trim() -ne '' })
    if ($entries.Count -eq 0) {
        $errors.Add("Empty manifest: data/models.tsv")
    }
    foreach ($line in $entries) {
        $parts = $line -split "`t"
        if ($parts.Count -ne 4) {
            $errors.Add("Malformed line in data/models.tsv: $line")
            continue
        }
        $file = $parts[0].Trim()
        $want = $parts[1].Trim().ToLowerInvariant()
        $name = $parts[2].Trim()
        $tag = $parts[3].Trim()
        if ($file -match '[/\\]' -or $file -eq '' -or $file -eq '.' -or $file -eq '..') {
            $errors.Add("Unsafe filename in data/models.tsv: $file")
            continue
        }
        if (-not $seen.Add($file)) {
            $errors.Add("Duplicate entry in data/models.tsv: $file")
        }
        if ($want -notmatch $shaPattern) {
            $errors.Add("Invalid SHA-256 in data/models.tsv for $file : $want")
        }
        if ($name -eq '' -or $tag -eq '' -or $tag -match '\s') {
            $errors.Add("Invalid metadata in data/models.tsv for $file : $line")
        }
    }
}

if ($errors.Count -gt 0) {
    foreach ($err in $errors) {
        Write-Error $err -ErrorAction Continue
    }
    exit 1
}

Write-Host "Verified $openccCount OpenCC file(s) and $($seen.Count) model manifest entries."

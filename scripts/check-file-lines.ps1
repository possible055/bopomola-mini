param(
    [int]$MaxLines = 1000
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$sourceDirs = @('apps', 'crates') | ForEach-Object { Join-Path $root $_ }

$violations = @()
$maxSeen = 0
$maxFile = ''
$checked = 0

Get-ChildItem -Path $sourceDirs -Recurse -File -Filter '*.rs' |
    Where-Object { $_.FullName -notmatch '\\target\\' } |
    ForEach-Object {
        $checked++
        $lines = [System.IO.File]::ReadAllLines($_.FullName).Length
        $rel = $_.FullName.Substring($root.Length + 1).Replace('\', '/')
        if ($lines -gt $maxSeen) {
            $maxSeen = $lines
            $maxFile = $rel
        }
        if ($lines -gt $MaxLines) {
            $violations += [PSCustomObject]@{ Lines = $lines; Path = $rel }
        }
    }

if ($violations.Count -gt 0) {
    [Console]::Error.WriteLine("Found $($violations.Count) Rust file(s) exceeding the $MaxLines-line hard limit:")
    foreach ($file in $violations | Sort-Object Lines -Descending) {
        [Console]::Error.WriteLine("$($file.Path): $($file.Lines) lines")
    }
    exit 1
}

Write-Host ("OK: {0} Rust files checked under apps/ and crates/; max is {1} lines ({2}), limit is {3}." -f $checked, $maxSeen, $maxFile, $MaxLines)

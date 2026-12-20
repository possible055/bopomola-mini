#requires -Version 7.0
param(
    [string]$Out = ''
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if ($Out -eq '') {
    $Out = Join-Path $root 'dist\LICENSES\THIRD-PARTY-RUST-NOTICES.txt'
}
$upstreamDir = Join-Path $root 'LICENSES\upstream-rust'

$targets = @('x86_64-pc-windows-msvc', 'i686-pc-windows-msvc')
$roots = @('bopomola-host', 'bopomola-tip', 'bopomola-settings')
$licenseNamePattern = '^(?i)(LICENSE|LICENCE|COPYING|NOTICE|UNLICENSE|COPYRIGHT)([._-].*)?$'
$excludedExt = @('.rs', '.toml', '.sh', '.ps1', '.py', '.json', '.yml', '.yaml', '.html', '.svg', '.png')

$fallbackMap = @{
    'accesskit'          = @{ Dir = 'accesskit'; Notice = '' }
    'accesskit_consumer' = @{ Dir = 'accesskit'; Notice = '' }
    'accesskit_windows'  = @{ Dir = 'accesskit'; Notice = '' }
    'accesskit_winit'    = @{ Dir = 'accesskit'; Notice = '' }
    'clipboard-win'      = @{ Dir = 'clipboard-win'; Notice = '' }
    'const-field-offset' = @{ Dir = 'slint-helper'; Notice = 'Copyright (c) SixtyFPS GmbH <info@slint.dev>' }
    'vtable'             = @{ Dir = 'slint-helper'; Notice = 'Copyright (c) SixtyFPS GmbH <info@slint.dev>' }
    'lyon_algorithms'    = @{ Dir = 'lyon'; Notice = '' }
    'lyon_extra'         = @{ Dir = 'lyon'; Notice = '' }
    'lyon_geom'          = @{ Dir = 'lyon'; Notice = '' }
    'lyon_path'          = @{ Dir = 'lyon'; Notice = '' }
    'profiling'          = @{ Dir = 'profiling'; Notice = '' }
    'skia-bindings'      = @{ Dir = 'rust-skia'; Notice = '' }
    'skia-safe'          = @{ Dir = 'rust-skia'; Notice = '' }
    'spirv'              = @{ Dir = 'rspirv'; Notice = '' }
    'taffy'              = @{ Dir = 'taffy'; Notice = '' }
}

$crates = @{}
foreach ($target in $targets) {
    $raw = & cargo metadata --locked --format-version 1 --filter-platform $target
    if ($LASTEXITCODE -ne 0) {
        throw "cargo metadata failed for $target (exit $LASTEXITCODE)"
    }
    $meta = $raw | ConvertFrom-Json
    $pkgById = @{}
    foreach ($p in $meta.packages) { $pkgById[$p.id] = $p }
    $nodeById = @{}
    foreach ($n in $meta.resolve.nodes) { $nodeById[$n.id] = $n }

    $queue = [Collections.Generic.Queue[string]]::new()
    $visited = [Collections.Generic.HashSet[string]]::new()
    foreach ($p in $meta.packages) {
        if ($roots -contains $p.name -and $null -eq $p.source) {
            if ($visited.Add($p.id)) { $queue.Enqueue($p.id) }
        }
    }

    while ($queue.Count -gt 0) {
        $id = $queue.Dequeue()
        $node = $nodeById[$id]
        if ($null -eq $node) { continue }
        foreach ($dep in $node.deps) {
            $isNormal = $false
            foreach ($dk in $dep.dep_kinds) {
                if ($null -eq $dk.kind) {
                    $isNormal = $true
                    break
                }
            }
            if (-not $isNormal) { continue }
            $depPkg = $pkgById[$dep.pkg]
            if ($null -eq $depPkg) { continue }
            $isProcMacroOnly = ($depPkg.targets.Count -gt 0) -and (@($depPkg.targets | Where-Object { $_.kind -notcontains 'proc-macro' }).Count -eq 0)
            if ($isProcMacroOnly) { continue }
            if ($visited.Add($dep.pkg)) {
                $queue.Enqueue($dep.pkg)
                if ($null -ne $depPkg.source) {
                    $crates[$dep.pkg] = $depPkg
                }
            }
        }
    }
}

$sorted = $crates.Values | Sort-Object name, version
$missingLicense = [Collections.Generic.List[string]]::new()
$sb = [Text.StringBuilder]::new()
[void]$sb.Append("THIRD-PARTY RUST DEPENDENCY NOTICES`n")
[void]$sb.Append("===================================`n`n")
[void]$sb.Append("Generated from Cargo.lock for the normal (non-proc-macro) dependencies linked into`n")
[void]$sb.Append("bopomola-host, bopomola-tip (x64 and i686), and bopomola-settings.`n")
[void]$sb.Append("Total third-party crates: $($sorted.Count)`n")

foreach ($pkg in $sorted) {
    $dir = Split-Path -Parent $pkg.manifest_path
    $files = @(Get-ChildItem -LiteralPath $dir -File | Where-Object {
        $_.Name -match $licenseNamePattern -and ($excludedExt -notcontains $_.Extension.ToLowerInvariant())
    } | Sort-Object Name)
    $extraNotice = ''
    $extraFiles = @()

    if ($files.Count -eq 0) {
        $slintRf = Join-Path $dir 'LICENSES\LicenseRef-Slint-Royalty-free-2.0.md'
        if (Test-Path -LiteralPath $slintRf -PathType Leaf) {
            $files = @(Get-Item -LiteralPath $slintRf)
            if ($pkg.name -eq 'i-slint-common') {
                $interDir = Join-Path $upstreamDir 'slint-inter'
                if (Test-Path -LiteralPath $interDir -PathType Container) {
                    $extraFiles = @(Get-ChildItem -LiteralPath $interDir -File | Sort-Object Name)
                }
            }
        } elseif ($fallbackMap.ContainsKey($pkg.name)) {
            $entry = $fallbackMap[$pkg.name]
            $extraNotice = $entry.Notice
            $fbPath = Join-Path $upstreamDir $entry.Dir
            if (Test-Path -LiteralPath $fbPath -PathType Container) {
                $files = @(Get-ChildItem -LiteralPath $fbPath -File | Sort-Object Name)
            }
        }
    }

    [void]$sb.Append("`n" + ('=' * 80) + "`n")
    [void]$sb.Append("$($pkg.name) $($pkg.version)`n")
    if ($pkg.license) { [void]$sb.Append("License: $($pkg.license)`n") }
    if ($pkg.repository) { [void]$sb.Append("Repository: $($pkg.repository)`n") }
    if ($pkg.authors -and $pkg.authors.Count -gt 0) {
        [void]$sb.Append("Authors: $($pkg.authors -join ', ')`n")
    }
    if ($extraNotice -ne '') {
        [void]$sb.Append("Notice: $extraNotice`n")
    }

    $allFiles = @($files) + @($extraFiles)
    if ($allFiles.Count -eq 0) {
        $missingLicense.Add("$($pkg.name) $($pkg.version) ($($pkg.license))")
        [void]$sb.Append("`n(No license file bundled in crate directory.)`n")
        continue
    }

    foreach ($file in $allFiles) {
        [void]$sb.Append("`n--- $($file.Name) ---`n")
        $text = [IO.File]::ReadAllText($file.FullName, [Text.UTF8Encoding]::new($false))
        $text = $text -replace "`r`n", "`n" -replace "`r", "`n"
        [void]$sb.Append($text.TrimEnd("`n"))
        [void]$sb.Append("`n")
    }
}

$outDir = Split-Path -Parent $Out
if ($outDir -and -not (Test-Path -LiteralPath $outDir -PathType Container)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}
[IO.File]::WriteAllText($Out, $sb.ToString(), [Text.UTF8Encoding]::new($false))

Write-Host "Generated $Out ($($sorted.Count) crates)"
if ($missingLicense.Count -gt 0) {
    Write-Warning "Crates without bundled license files ($($missingLicense.Count)): $($missingLicense -join '; ')"
}

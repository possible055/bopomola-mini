#requires -Version 7.0
<#
.SYNOPSIS
    Deletes build artifacts in target\ that the project's standard builds no longer use.

.DESCRIPTION
    Cargo never deletes old artifacts. Every Rust update, feature combination, `-p` build or Cargo.lock change leaves a
    full set of compiled units behind, so target\ only grows.

    The script runs the standard builds below with --message-format=json. Cargo reports every unit of the build graph,
    fresh or rebuilt, so the reported files are exactly what those builds need. It then deletes, in each profile
    directory:
      - build\PACKAGE\HASH\  compiled units and build-script outputs no build reported;
      - incremental\  per crate, every directory beyond the number of units the builds have for that crate, oldest first;
      - deps\ files and build\PACKAGE-HASH\ directories left by Cargo before 1.100, which no longer uses either.
    The builds run first and are matched together, because one build can write into another's directory: the i686 TIP
    build puts its build scripts and proc macros in release\. Only files it can positively identify are deleted;
    anything else (examples\, .fingerprint\, the copied binaries in the profile directory itself, profile directories
    with no build below) is left alone. It needs the directory layout of Cargo 1.100 or later: a reported file that belongs
    to no build\PACKAGE\HASH\ directory stops the script before anything is deleted.

    A build that fails reports only part of the graph. If the failure is a compile error, every unit of the packages that
    failed is kept (and all of incremental\ if a library failed), and the rest is cleaned. Any other failure (a build
    script, the network, Cargo.lock) deletes nothing at all. Deleted units are rebuilt by Cargo on next use. The builds
    themselves rebuild whatever changed since the last build, so a run can take a few minutes.

.PARAMETER Only
    Delete only in these profile directories, e.g. debug or release. All builds still run, so files one build keeps in
    another build's directory are seen. Default: every profile directory below that exists.

.PARAMETER TargetDir
    Default: $env:CARGO_TARGET_DIR, else target\ under the repository root.

.PARAMETER RegisterTask
    Registers a daily Windows scheduled task (04:00, only after 10 idle minutes; runs at the next chance if missed) that
    runs this script, then exits. Remove it with: Unregister-ScheduledTask -TaskName 'BopoMola Mini target cleanup'

.EXAMPLE
    pwsh scripts\clean-target.ps1 -WhatIf -Verbose
    Shows what would be deleted, per unit, without deleting anything.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [string[]]$Only,
    [string]$TargetDir,
    [switch]$IncludeTests,
    [switch]$RegisterTask
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$taskName = 'BopoMola Mini target cleanup'

if ($RegisterTask) {
    $action = New-ScheduledTaskAction -Execute 'pwsh.exe' -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -File `"$PSCommandPath`"" -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -Daily -At '04:00'
    $settings = New-ScheduledTaskSettingsSet -RunOnlyIfIdle -IdleDuration '00:10:00' -IdleWaitTimeout '02:00:00' -StartWhenAvailable -ExecutionTimeLimit '02:00:00'
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Description "Runs $PSCommandPath (deletes unused Cargo build artifacts)." | Out-Null
    Write-Host "Registered scheduled task '$taskName'."
    return
}

if (-not $TargetDir) { $TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root 'target' } }
$TargetDir = [IO.Path]::GetFullPath($TargetDir)
$env:CARGO_TARGET_DIR = $TargetDir

# The standard builds, by the profile directory each one targets. The release sets are scripts\build.ps1's commands:
# keep the two in step, or the next run deletes what build.ps1 needs (it is then rebuilt; nothing breaks). The clippy and
# check entries are the hooks in .pre-commit-config.yaml: without them every cleanup makes the next commit start cold.
$debugBuilds = @(
    , @('build', '--workspace', '--keep-going')
    , @('clippy', '--workspace', '--all-targets', '--locked', '--', '-D', 'warnings')
)
if ($IncludeTests) {
    $debugBuilds += , @('build', '--workspace', '--all-targets', '--keep-going', '--profile', 'test')
}

$builds = [ordered]@{
    # `cargo build` uses the dev profile and `cargo test` the test profile; both write to debug\.
    'debug'                        = $debugBuilds
    'release'                      = @(
        , @('build', '--release', '-p', 'bopomola-host', '-p', 'bopomola-tip', '-p', 'bopomola-settings')
        , @('build', '--release', '-p', 'bopomola-engine', '--bin', 'shanjie-eval')
    )
    'i686-pc-windows-msvc\release' = @(
        , @('build', '--release', '--target', 'i686-pc-windows-msvc', '-p', 'bopomola-tip')
    )
    'i686-pc-windows-msvc\debug'   = @(
        , @('clippy', '--locked', '--target', 'i686-pc-windows-msvc', '-p', 'bopomola-tip', '--all-targets', '--', '-D', 'warnings')
    )
}

# Names with a 16-hex metadata hash: unit files (extensions after the hash) and the build directories of older Cargo.
$unitPattern = '^(?<name>.+?)-(?<hash>[0-9a-f]{16})(?:\..+)?$'
$logFile = Join-Path $TargetDir 'clean-target.log'
$sep = [IO.Path]::DirectorySeparatorChar

function Write-Log([string]$text) {
    Write-Host $text
    if (-not $WhatIfPreference -and (Test-Path -LiteralPath $TargetDir)) {
        Add-Content -LiteralPath $logFile -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text"
    }
}

function Get-TreeBytes([IO.FileSystemInfo]$item) {
    if ($item -is [IO.FileInfo]) { return $item.Length }
    $sum = (Get-ChildItem -LiteralPath $item.FullName -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
    if ($sum) { return [long]$sum } else { return 0L }
}

if (-not (Test-Path -LiteralPath $TargetDir)) {
    Write-Host "No target directory at $TargetDir."
    return
}

# Profile directories that exist, longest path first so a file is matched to the most specific one.
$profiles = @($builds.Keys | Where-Object { Test-Path -LiteralPath (Join-Path $TargetDir "$_\build") } |
        ForEach-Object { [pscustomobject]@{ Name = $_; Dir = Join-Path $TargetDir $_ } } |
        Sort-Object { $_.Dir.Length } -Descending)
$used = @{}
foreach ($p in $profiles) {
    $used[$p.Name] = @{
        Units      = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)   # PACKAGE\HASH
        CrateUnits = @{}   # workspace crate name -> set of unit ids
    }
}
$failed = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)           # crates with compile errors
$failedPackages = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$libFailed = $false

function Find-Profile([string]$path) {
    foreach ($p in $profiles) {
        if ($path.StartsWith($p.Dir + $sep, [StringComparison]::OrdinalIgnoreCase)) { return $p }
    }
    return $null
}

# Package ids end in "#NAME@VERSION", or in "/NAME#VERSION" when the directory has the package's name.
function Get-PackageName([string]$id) {
    $source, $spec = $id -split '#', 2
    if ($spec.Contains('@')) { return ($spec -split '@')[0] }
    return ($source -split '[/\\?]' | Where-Object { $_ })[-1]
}

# Records the unit of one reported file.
function Add-UsedFile([string]$path) {
    $p = Find-Profile $path
    if (-not $p) { return }
    $units = $used[$p.Name].Units
    $rel = [IO.Path]::GetRelativePath($p.Dir, $path) -split '[\\/]'
    if ($rel.Count -ge 4 -and $rel[0] -eq 'build' -and $rel[2] -match '^[0-9a-f]{16}$') {
        [void]$units.Add("$($rel[1])\$($rel[2])")
        return
    }
    # A final binary or library is reported by its copy in the profile directory: a hard link to the unit's file, whose
    # name has "_" for "-" and, for a lib, the unit hash.
    $copy = Get-Item -LiteralPath $path
    $stem, $ext = $copy.Name.Replace('-', '_') -split '(?=\.)', 2
    $originals = @(Get-ChildItem -Path (Join-Path $p.Dir "build\*\*\out\$stem*$ext") -File |
            Where-Object { $_.Name -match "^$stem(-[0-9a-f]{16})?$([regex]::Escape($ext))$" -and
                $_.Length -eq $copy.Length -and $_.LastWriteTimeUtc -eq $copy.LastWriteTimeUtc })
    if ($originals.Count -eq 0) { throw "No unit under $($p.Dir)\build holds $path. Nothing deleted." }
    foreach ($o in $originals) { [void]$units.Add("$($o.Directory.Parent.Parent.Name)\$($o.Directory.Parent.Name)") }
}

Push-Location $root
try {
    Write-Log "clean-target: $TargetDir ($(& rustc --version))"

    foreach ($name in $builds.Keys) {
        if (-not ($profiles | Where-Object Name -eq $name)) { continue }
        foreach ($cmd in $builds[$name]) {
            Write-Verbose "cargo $($cmd -join ' ') --message-format=json"
            # Right after the subcommand: clippy passes everything behind `--` on to the compiler.
            $rest = $cmd[1..($cmd.Count - 1)]
            $lines = & cargo $cmd[0] '--message-format=json' @rest 2>$null
            $exit = $LASTEXITCODE
            $errors = 0
            foreach ($line in $lines) {
                if (-not $line.StartsWith('{')) { continue }
                $msg = $line | ConvertFrom-Json
                switch ($msg.reason) {
                    'compiler-message' {
                        if ($msg.message.level -eq 'error') {
                            $errors++
                            [void]$failed.Add($msg.target.name.Replace('-', '_'))
                            [void]$failedPackages.Add((Get-PackageName $msg.package_id))
                            if ($msg.target.kind | Where-Object { $_ -in 'lib', 'rlib', 'dylib', 'cdylib', 'staticlib', 'proc-macro' }) { $libFailed = $true }
                        }
                    }
                    'build-script-executed' { Add-UsedFile (Join-Path $msg.out_dir 'x') }
                    'compiler-artifact' {
                        foreach ($f in $msg.filenames) { Add-UsedFile $f }
                        if ($msg.package_id -like 'path+file*' -and $msg.filenames.Count -gt 0) {
                            # One incremental directory per workspace unit: count units per crate name.
                            $p = Find-Profile $msg.filenames[0]
                            if ($p) {
                                $crate = $msg.target.name.Replace('-', '_')
                                $id = "$($cmd[0])|$($msg.package_id)|$($msg.target.name)|$($msg.target.kind -join ',')|$($msg.profile.test)|$($msg.profile.opt_level)|$($msg.profile.debuginfo)|$($msg.features -join ',')"
                                $cu = $used[$p.Name].CrateUnits
                                if (-not $cu.ContainsKey($crate)) { $cu[$crate] = [Collections.Generic.HashSet[string]]::new() }
                                [void]$cu[$crate].Add($id)
                            }
                        }
                    }
                }
            }
            if ($exit -ne 0 -and $errors -eq 0) {
                Write-Log "  cargo $($cmd -join ' ') failed (exit $exit) without a compile error: nothing deleted."
                return
            }
        }
    }
    if ($failed.Count -gt 0) { Write-Log "  compile errors in $(($failed | Sort-Object) -join ', '): their units are kept." }

    $totalBytes = 0L
    foreach ($p in ($profiles | Sort-Object Name)) {
        if ($Only -and $p.Name -notin $Only) { continue }
        $u = $used[$p.Name]
        if ($u.Units.Count -eq 0) {
            Write-Log "  $($p.Name): the builds reported no units here; nothing deleted."
            continue
        }

        $doomed = [Collections.Generic.List[IO.FileSystemInfo]]::new()
        $units = @{}            # unit -> name shown with -Verbose
        $artifactTimes = @{}    # crate name -> write times of its kept artifacts
        function Add-ArtifactTime([string]$crate, [datetime]$time) {
            if (-not $artifactTimes.ContainsKey($crate)) { $artifactTimes[$crate] = [Collections.Generic.List[datetime]]::new() }
            $artifactTimes[$crate].Add($time)
        }
        foreach ($package in Get-ChildItem -LiteralPath (Join-Path $p.Dir 'build') -Directory -Force) {
            if ($package.Name -match $unitPattern) {
                $doomed.Add($package); $units["build\$($package.Name)"] = "build\$($package.Name)"
                continue
            }
            foreach ($d in Get-ChildItem -LiteralPath $package.FullName -Directory -Force | Where-Object Name -Match '^[0-9a-f]{16}$') {
                $unit = "$($package.Name)\$($d.Name)"
                if ($u.Units.Contains($unit)) {
                    Get-ChildItem -LiteralPath (Join-Path $d.FullName 'out') -File -ErrorAction SilentlyContinue |
                        Where-Object Extension -In '.rlib', '.rmeta', '.dll', '.exe' |
                        ForEach-Object { Add-ArtifactTime ($_.Name -replace '^lib(?=.+\.(rlib|rmeta)$)' -replace '(-[0-9a-f]{16})?\.\w+$') $_.LastWriteTimeUtc }
                } elseif (-not $failedPackages.Contains($package.Name)) {
                    $doomed.Add($d); $units["build\$unit"] = "build\$unit"
                }
            }
        }
        foreach ($f in Get-ChildItem -LiteralPath (Join-Path $p.Dir 'deps') -File -Force -ErrorAction SilentlyContinue) {
            if ($f.Name -match $unitPattern) {
                $doomed.Add($f); $units["deps\$($Matches.hash)"] = "deps\$($Matches.name)-$($Matches.hash)"
            }
        }
        $incDir = Join-Path $p.Dir 'incremental'
        if ((Test-Path -LiteralPath $incDir) -and -not $libFailed) {
            $byCrate = Get-ChildItem -LiteralPath $incDir -Directory -Force | Where-Object { $_.Name.LastIndexOf('-') -gt 0 } |
                Group-Object { $_.Name.Substring(0, $_.Name.LastIndexOf('-')) }
            foreach ($group in $byCrate) {
                if ($failed.Contains($group.Name)) { continue }
                $keep = if ($u.CrateUnits.ContainsKey($group.Name)) { $u.CrateUnits[$group.Name].Count } else { 0 }
                # rustc writes a unit's incremental session and its output in the same compilation, so keep the
                # directories written closest to a kept artifact of that crate; without one, the newest.
                $times = $artifactTimes[$group.Name]
                $ranked = if ($times) {
                    $group.Group | Sort-Object { $t = $_.LastWriteTimeUtc; ($times | ForEach-Object { [Math]::Abs(($_ - $t).TotalSeconds) } | Measure-Object -Minimum).Minimum }
                } else {
                    $group.Group | Sort-Object LastWriteTimeUtc -Descending
                }
                foreach ($d in ($ranked | Select-Object -Skip $keep)) {
                    $doomed.Add($d); $units["incremental\$($d.Name)"] = "incremental\$($d.Name)"
                }
            }
        }

        $bytes = 0L
        foreach ($item in $doomed) { $bytes += Get-TreeBytes $item }
        $mb = [Math]::Round($bytes / 1MB, 1)
        foreach ($x in ($units.Values | Sort-Object)) { Write-Verbose "  $($p.Name)\$x" }
        if ($doomed.Count -eq 0) {
            Write-Log "  $($p.Name): nothing unused."
        } elseif ($PSCmdlet.ShouldProcess("$($p.Name) ($($units.Count) units, $mb MB)", 'Delete unused build artifacts')) {
            foreach ($item in $doomed) { Remove-Item -LiteralPath $item.FullName -Recurse -Force -ErrorAction SilentlyContinue -WhatIf:$false }
            Write-Log "  $($p.Name): deleted $($units.Count) units, $mb MB."
            $totalBytes += $bytes
        }
    }
    if (-not $WhatIfPreference) { Write-Log "clean-target: freed $([Math]::Round($totalBytes / 1MB, 1)) MB." }
} finally {
    Pop-Location
}

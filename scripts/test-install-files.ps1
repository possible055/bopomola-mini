#requires -Version 7.0
$ErrorActionPreference = 'Stop'

$script = Join-Path $PSScriptRoot 'install.ps1'
$base = Join-Path ([IO.Path]::GetTempPath()) "bopomola-install-upgrade-$PID"
if (Test-Path -LiteralPath $base) {
    Remove-Item -LiteralPath $base -Recurse -Force
}

try {
    $withDll = Join-Path $base 'dist-with-dll'
    $withoutDll = Join-Path $base 'dist-without-dll'
    $installDir = Join-Path $base 'installed'

    $rejected = $false
    try {
        & $script -DistDir $withoutDll -InstallDir $installDir
    } catch {
        if ($_.Exception.Message -match '-DistDir requires -FilesOnly') {
            $rejected = $true
        } else {
            throw
        }
    }
    if (-not $rejected -or (Test-Path -LiteralPath $installDir)) {
        throw 'Expected -DistDir without -FilesOnly to be rejected before creating InstallDir.'
    }

    $installDirRejected = $false
    try {
        & $script -InstallDir $installDir
    } catch {
        if ($_.Exception.Message -match '-InstallDir requires -FilesOnly') {
            $installDirRejected = $true
        } else {
            throw
        }
    }
    if (-not $installDirRejected -or (Test-Path -LiteralPath $installDir)) {
        throw 'Expected -InstallDir without -FilesOnly to be rejected before creating InstallDir.'
    }

    function Initialize-StubDist([string]$Dir, [bool]$IncludeDll) {
        New-Item -ItemType Directory -Path (Join-Path $Dir 'data'), (Join-Path $Dir 'LICENSES') -Force | Out-Null
        foreach ($rel in @(
            'bopomola-mini-host.exe',
            'bopomola-mini-settings.exe',
            'bopomola-mini-switch.exe',
            'bopomola_mini_tip.dll',
            'bopomola_mini_tip32.dll',
            'LICENSE',
            'data\lexicon.bin',
            'LICENSES\notice.txt'
        )) {
            [IO.File]::WriteAllText((Join-Path $Dir $rel), 'stub')
        }
        if ($IncludeDll) {
            [IO.File]::WriteAllText((Join-Path $Dir 'dnnl.dll'), 'onednn-v1')
        }
    }

    Initialize-StubDist $withDll $true
    Initialize-StubDist $withoutDll $false

    $installedDll = Join-Path $installDir 'dnnl.dll'
    & $script -DistDir $withDll -InstallDir $installDir -FilesOnly
    if (-not (Test-Path -LiteralPath (Join-Path $installDir 'bopomola-mini-switch.exe') -PathType Leaf)) {
        throw 'Expected the uninstall input method switch tool to be installed.'
    }
    if ([IO.File]::ReadAllText($installedDll) -ne 'onednn-v1') {
        throw 'Expected dnnl.dll to be installed.'
    }

    & $script -DistDir $withoutDll -InstallDir $installDir -FilesOnly
    if (Test-Path -LiteralPath $installedDll) {
        throw 'Upgrade without dnnl.dll must remove old dnnl.dll.'
    }

    & $script -DistDir $withDll -InstallDir $installDir -FilesOnly
    if (-not (Test-Path -LiteralPath $installedDll)) {
        throw 'Expected dnnl.dll to be reinstalled.'
    }

    $lock = [IO.File]::Open($installedDll, [IO.FileMode]::Open, [IO.FileAccess]::Read, ([IO.FileShare]::Read -bor [IO.FileShare]::Delete))
    try {
        & $script -DistDir $withoutDll -InstallDir $installDir -FilesOnly
        if (Test-Path -LiteralPath $installedDll) {
            throw 'Locked old dnnl.dll must be moved out of the loadable path.'
        }
    } finally {
        $lock.Dispose()
    }

    $leftoverOld = Join-Path $installDir 'dnnl.dll.old-previous'
    [IO.File]::WriteAllText($leftoverOld, 'stale')
    & $script -DistDir $withoutDll -InstallDir $installDir -FilesOnly
    if ((Test-Path -LiteralPath $installedDll) -or (Test-Path -LiteralPath $leftoverOld)) {
        throw 'Subsequent upgrade must clean up unlocked dnnl.dll.old-*.'
    }

    $junctionTarget = Join-Path $base 'junction-target'
    $junctionDir = Join-Path $base 'junction-install'
    New-Item -ItemType Directory -Path $junctionTarget -Force | Out-Null
    New-Item -ItemType Junction -Path $junctionDir -Target $junctionTarget | Out-Null
    foreach ($candidate in @($junctionDir, "$junctionDir\", "$junctionDir\\")) {
        $junctionRejected = $false
        try {
            & $script -DistDir $withoutDll -InstallDir $candidate -FilesOnly
        } catch {
            if ($_.Exception.Message -match 'reparse point') {
                $junctionRejected = $true
            } else {
                throw
            }
        }
        if (-not $junctionRejected -or (Get-ChildItem -LiteralPath $junctionTarget -Force).Count -ne 0) {
            throw "Expected reparse-point InstallDir '$candidate' to be rejected before writing files."
        }
    }

    Write-Host 'OK: install.ps1 file-replacement and stale dnnl.dll checks passed.'
} finally {
    if (Test-Path -LiteralPath $base) {
        Remove-Item -LiteralPath $base -Recurse -Force -ErrorAction SilentlyContinue
    }
}

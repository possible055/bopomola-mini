#requires -Version 7.0
<#
.SYNOPSIS
    Installs BopoMola Mini from dist\ into C:\Program Files\BopoMola Mini and registers x64 + x86 TSF TIPs.
.DESCRIPTION
    - Stops running bopomola-mini-host.exe if present.
    - Uses rename-then-copy for locked TIP DLLs (bopomola_mini_tip.dll and bopomola_mini_tip32.dll).
    - Replaces data\ and LICENSES\ as whole directories, so an upgrade never mixes old and new files.
    - Registers x64 DLL with System32\regsvr32.exe and x86 DLL with SysWOW64\regsvr32.exe.
    - Adds HKLM Run entry for bopomola-mini-host.exe --resident --logon.
    - Optionally copies existing upstream learning.tsv on first install only.
    - For file-copy tests, use -FilesOnly with -DistDir and a temporary -InstallDir.
#>
param(
    [string]$InstallDir = '',
    [string]$DistDir = '',
    [switch]$CopyUpstreamLearning,
    [switch]$Uninstall,
    [switch]$FilesOnly
)

$ErrorActionPreference = 'Stop'
if ($DistDir -ne '' -and -not $FilesOnly) {
    throw '-DistDir requires -FilesOnly.'
}
if ($InstallDir -ne '' -and -not $FilesOnly) {
    throw '-InstallDir requires -FilesOnly.'
}
$programFiles = [Environment]::GetFolderPath('ProgramFiles')
if ([string]::IsNullOrWhiteSpace($programFiles)) {
    throw 'Cannot resolve Program Files directory.'
}
if ($InstallDir -eq '') {
    $InstallDir = Join-Path $programFiles 'BopoMola Mini'
}
$root = Split-Path -Parent $PSScriptRoot
$dist = if ($DistDir -ne '') { $DistDir } else { Join-Path $root 'dist' }
$runKey = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Run'
$runName = 'BopoMolaMiniHost'

if ($FilesOnly -and ($CopyUpstreamLearning -or $Uninstall)) {
    throw 'Cannot combine -FilesOnly with -CopyUpstreamLearning or -Uninstall.'
}

$principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
$elevated = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

if ($CopyUpstreamLearning) {
    if ($Uninstall -or $elevated) {
        throw 'Run install.ps1 -CopyUpstreamLearning from a non-elevated PowerShell session without -Uninstall. Setup will request elevation.'
    }
    $setup = [Diagnostics.ProcessStartInfo]::new((Join-Path $PSHOME 'pwsh.exe'))
    $setup.UseShellExecute = $true
    $setup.Verb = 'runas'
    $setup.WindowStyle = 'Hidden'
    foreach ($arg in @('-NoProfile', '-NonInteractive', '-File', $PSCommandPath)) {
        $setup.ArgumentList.Add($arg)
    }
    $process = [Diagnostics.Process]::Start($setup)
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        throw "Elevated installation failed ($($process.ExitCode)). Run install.ps1 as administrator without -CopyUpstreamLearning to see installation errors."
    }

    $base = [Environment]::GetFolderPath('LocalApplicationData')
    $src = Join-Path $base 'Shanjie\learning\learning.tsv'
    $dir = Join-Path $base 'BopoMolaMini\learning'
    $dst = Join-Path $dir 'learning.tsv'
    if ((Test-Path -LiteralPath $src -PathType Leaf) -and -not (Test-Path -LiteralPath $dst)) {
        [IO.Directory]::CreateDirectory($dir) | Out-Null
        [IO.File]::Copy($src, $dst, $false)
        Write-Host 'Copied upstream learning memory.'
    } else {
        Write-Host 'Skipped import: source missing or destination already exists.'
    }
    Write-Host "Installed BopoMola Mini into $InstallDir. Sign out and back in to reload the TIP."
    return
}

if (-not $FilesOnly -and -not $elevated) {
    throw 'Run install.ps1 as administrator, or use -CopyUpstreamLearning from a non-elevated session.'
}

function Stop-MiniHost {
    if ($FilesOnly) { return }
    $targetExe = Join-Path $InstallDir 'bopomola-mini-host.exe'
    Get-Process -Name 'bopomola-mini-host' -ErrorAction SilentlyContinue |
        Where-Object { -not $_.Path -or $_.Path -ieq $targetExe } |
        Stop-Process -Force
}

function Assert-NotReparsePoint([string]$Path) {
    $trimmed = $Path
    while (($next = [IO.Path]::TrimEndingDirectorySeparator($trimmed)) -ne $trimmed) {
        $trimmed = $next
    }
    if (Test-Path -LiteralPath $trimmed) {
        $item = Get-Item -LiteralPath $trimmed -Force
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Refusing to operate on reparse point: $trimmed"
        }
    }
}

if ($Uninstall) {
    Assert-NotReparsePoint $programFiles
    Assert-NotReparsePoint $InstallDir
    $switchTool = Join-Path $InstallDir 'bopomola-mini-switch.exe'
    Assert-NotReparsePoint $switchTool
    if (Test-Path -LiteralPath $switchTool -PathType Leaf) {
        $switch = Start-Process -FilePath $switchTool -ArgumentList '--before-uninstall' -WindowStyle Hidden -Wait -PassThru
        if ($switch.ExitCode -notin 0, 10) {
            Write-Warning "Cannot confirm the input method switch ($($switch.ExitCode)). Use Win+Space to select another input method."
        }
    } else {
        Write-Warning 'The installed version has no switch tool. Use Win+Space to select another input method.'
    }
    $dll64 = Join-Path $InstallDir 'bopomola_mini_tip.dll'
    $dll32 = Join-Path $InstallDir 'bopomola_mini_tip32.dll'
    Assert-NotReparsePoint $dll64
    Assert-NotReparsePoint $dll32
    if (Test-Path -LiteralPath $dll64) {
        $u64 = Start-Process -FilePath "$env:SystemRoot\System32\regsvr32.exe" -ArgumentList @('/s', '/u', "`"$dll64`"") -Wait -PassThru
        if ($u64.ExitCode -ne 0) { throw "regsvr32 /u x64 failed ($($u64.ExitCode))" }
    }
    if (Test-Path -LiteralPath $dll32) {
        $u32 = Start-Process -FilePath "$env:SystemRoot\SysWOW64\regsvr32.exe" -ArgumentList @('/s', '/u', "`"$dll32`"") -Wait -PassThru
        if ($u32.ExitCode -ne 0) { throw "regsvr32 /u x86 failed ($($u32.ExitCode))" }
    }
    Stop-MiniHost
    if ((Test-Path -LiteralPath $runKey) -and $null -ne (Get-Item -LiteralPath $runKey).GetValue($runName)) {
        Remove-ItemProperty -LiteralPath $runKey -Name $runName
    }
    Write-Host "Unregistered BopoMola Mini. Remove $InstallDir manually after reboot if DLLs remain locked."
    exit 0
}

if (-not (Test-Path -LiteralPath $dist -PathType Container)) {
    throw "Missing dist\ directory. Run scripts\build.ps1 first."
}
$requiredFiles = @(
    'bopomola-mini-host.exe',
    'bopomola-mini-settings.exe',
    'bopomola-mini-switch.exe',
    'bopomola_mini_tip.dll',
    'bopomola_mini_tip32.dll',
    'LICENSE'
)
foreach ($rel in $requiredFiles) {
    $p = Join-Path $dist $rel
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
        throw "Missing required staged file: $p"
    }
}
$requiredDirs = @('data', 'LICENSES')
if (-not $FilesOnly) {
    $requiredDirs += @('data\lexicon', 'data\lm', 'data\packs')
}
foreach ($rel in $requiredDirs) {
    $p = Join-Path $dist $rel
    if (-not (Test-Path -LiteralPath $p -PathType Container)) {
        throw "Missing required staged directory: $p"
    }
}

# Replaces a directory as a whole. Copy-Item onto a directory that exists would put the copy inside it (data\data) and
# leave the old files in use. The old directory stays in place until the new copy is complete.
function Copy-ReplaceDirectory([string]$Src, [string]$Dst) {
    $leaf = Split-Path -Leaf $Dst
    $suffix = [guid]::NewGuid().ToString('N').Substring(0, 8)
    $new = "$Dst.new-$suffix"
    $old = "$Dst.old-$suffix"
    try {
        Copy-Item -LiteralPath $Src -Destination $new -Recurse -Force
        if (Test-Path -LiteralPath $Dst) {
            # Typing in any app starts the host again, and its open model files block the rename: stop it right before each try.
            for ($try = 1; ; $try++) {
                Stop-MiniHost
                if (-not $FilesOnly) { Start-Sleep -Milliseconds 300 }
                try {
                    Rename-Item -LiteralPath $Dst -NewName "$leaf.old-$suffix"
                    break
                } catch {
                    if ($try -ge 5) { throw }
                    if ($FilesOnly) { Start-Sleep -Milliseconds 20 }
                }
            }
        }
        Rename-Item -LiteralPath $new -NewName $leaf
    } catch {
        if ((Test-Path -LiteralPath $old) -and -not (Test-Path -LiteralPath $Dst)) {
            Rename-Item -LiteralPath $old -NewName $leaf
        }
        Remove-Item -LiteralPath $new -Recurse -Force -ErrorAction SilentlyContinue
        throw
    }
    Remove-Item -LiteralPath $old -Recurse -Force -ErrorAction SilentlyContinue
}

function Copy-ReplaceLocked([string]$Src, [string]$Dst) {
    if (Test-Path -LiteralPath $Dst -PathType Leaf) {
        $leaf = Split-Path -Leaf $Dst
        $old = "$Dst.old-$([guid]::NewGuid().ToString('N').Substring(0,8))"
        $renamed = $false
        try {
            Rename-Item -LiteralPath $Dst -NewName (Split-Path -Leaf $old) -Force
            $renamed = $true
            Copy-Item -LiteralPath $Src -Destination $Dst -Force
            Remove-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue
            return
        } catch {
            if ($renamed -and (Test-Path -LiteralPath $old -PathType Leaf) -and -not (Test-Path -LiteralPath $Dst)) {
                Rename-Item -LiteralPath $old -NewName $leaf -Force -ErrorAction SilentlyContinue
            }
            throw
        }
    }
    Copy-Item -LiteralPath $Src -Destination $Dst -Force
}

function Remove-LockedFile([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return
    }
    $leaf = Split-Path -Leaf $Path
    $suffix = [guid]::NewGuid().ToString('N').Substring(0, 8)
    $old = "$Path.old-$suffix"
    for ($try = 1; ; $try++) {
        try {
            Rename-Item -LiteralPath $Path -NewName "$leaf.old-$suffix" -Force
            break
        } catch {
            if ($try -ge 5) { throw }
            Stop-MiniHost
            Start-Sleep -Milliseconds $(if ($FilesOnly) { 20 } else { 300 })
        }
    }
    Remove-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue
}

Stop-MiniHost
if (-not $FilesOnly) {
    Assert-NotReparsePoint $programFiles
    Start-Sleep -Milliseconds 300
}
Assert-NotReparsePoint $InstallDir

New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
Assert-NotReparsePoint $InstallDir

# Clean up any leftover .old-* and .new-* files and directories from prior updates.
foreach ($filter in @('*.old-*', '*.new-*')) {
    Get-ChildItem -LiteralPath $InstallDir -Filter $filter -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}

Copy-ReplaceLocked (Join-Path $dist 'bopomola-mini-host.exe') (Join-Path $InstallDir 'bopomola-mini-host.exe')
Copy-ReplaceLocked (Join-Path $dist 'bopomola-mini-settings.exe') (Join-Path $InstallDir 'bopomola-mini-settings.exe')
Copy-ReplaceLocked (Join-Path $dist 'bopomola-mini-switch.exe') (Join-Path $InstallDir 'bopomola-mini-switch.exe')
Copy-ReplaceLocked (Join-Path $dist 'bopomola_mini_tip.dll') (Join-Path $InstallDir 'bopomola_mini_tip.dll')
Copy-ReplaceLocked (Join-Path $dist 'bopomola_mini_tip32.dll') (Join-Path $InstallDir 'bopomola_mini_tip32.dll')
$distOneDnn = Join-Path $dist 'dnnl.dll'
$installOneDnn = Join-Path $InstallDir 'dnnl.dll'
if (Test-Path -LiteralPath $distOneDnn -PathType Leaf) {
    Copy-ReplaceLocked $distOneDnn $installOneDnn
} else {
    Remove-LockedFile $installOneDnn
}

foreach ($item in @('data', 'LICENSE', 'LICENSES')) {
    $src = Join-Path $dist $item
    $dst = Join-Path $InstallDir $item
    if (Test-Path -LiteralPath $src -PathType Container) {
        Copy-ReplaceDirectory $src $dst
    } elseif (Test-Path -LiteralPath $src -PathType Leaf) {
        Copy-Item -LiteralPath $src -Destination $dst -Force
    }
}

if ($FilesOnly) {
    return
}

# Register 64-bit and 32-bit (WOW64) TSF TIPs.
$r64 = Start-Process -FilePath "$env:SystemRoot\System32\regsvr32.exe" -ArgumentList @('/s', "`"$(Join-Path $InstallDir 'bopomola_mini_tip.dll')`"") -Wait -PassThru
if ($r64.ExitCode -ne 0) { throw "regsvr32 x64 failed ($($r64.ExitCode))" }

$r32 = Start-Process -FilePath "$env:SystemRoot\SysWOW64\regsvr32.exe" -ArgumentList @('/s', "`"$(Join-Path $InstallDir 'bopomola_mini_tip32.dll')`"") -Wait -PassThru
if ($r32.ExitCode -ne 0) { throw "regsvr32 x86 failed ($($r32.ExitCode))" }

# Register logon auto-start for the resident host.
$hostCmd = "`"$(Join-Path $InstallDir 'bopomola-mini-host.exe')`" --resident --logon"
Set-ItemProperty -Path $runKey -Name $runName -Value $hostCmd

Write-Host "Installed BopoMola Mini into $InstallDir"
Write-Host "If upgrading while apps were open, sign out and back in to load the updated DLLs."

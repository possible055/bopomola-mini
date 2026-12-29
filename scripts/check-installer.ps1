#requires -Version 7.0
#requires -RunAsAdministrator
param(
    [Parameter(Mandatory)]
    [string]$Installer
)

$ErrorActionPreference = 'Stop'
$app = Join-Path $env:ProgramFiles 'BopoMola Mini'
$run = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Run'
$clsid = '{4A3FEA83-C797-4C97-9AFC-8BB44B6FBBB9}'
$servers = @{
    "HKLM:\SOFTWARE\Classes\CLSID\$clsid" = 'bopomola_mini_tip.dll'
    "HKLM:\SOFTWARE\Classes\WOW6432Node\CLSID\$clsid" = 'bopomola_mini_tip32.dll'
}
$tip = "HKLM:\SOFTWARE\Microsoft\CTF\TIP\$clsid"
$uninstall = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\BopoMolaMini_is1'

function Get-PendingPaths {
    $key = Get-Item 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager'
    foreach ($name in 'PendingFileRenameOperations', 'PendingFileRenameOperations2') {
        foreach ($path in $key.GetValue($name)) {
            if ($path) { ($path -replace '^(?:\*[12])?!?\\\?\?\\', '').TrimEnd('\') }
        }
    }
}

function Assert-NoPendingInstallFiles {
    $pending = @(Get-PendingPaths)
    foreach ($path in $pending) {
        if ($path -eq $app -or $path.StartsWith("$app\", [StringComparison]::OrdinalIgnoreCase)) {
            throw "Pending operation at the Mini installation path: $path"
        }
    }
    foreach ($dir in Get-ChildItem -LiteralPath $env:ProgramFiles -Filter '*.BopoMolaMini.pending' -Directory) {
        $dirIndex = [array]::IndexOf($pending, $dir.FullName)
        if ($dirIndex -lt 0) { throw "Unscheduled Mini backup directory: $dir" }
        foreach ($file in Get-ChildItem -LiteralPath $dir.FullName -File) {
            $index = [array]::IndexOf($pending, $file.FullName)
            if ($index -lt 0 -or $index -ge $dirIndex) { throw "Missing or out-of-order cleanup: $file" }
        }
    }
}

function Assert-NotInstalled {
    Assert-NoPendingInstallFiles
    foreach ($path in @($app, $tip, $uninstall) + $servers.Keys) {
        if (Test-Path -LiteralPath $path) { throw "Unexpected installation state: $path" }
    }
    if ($null -ne (Get-Item -LiteralPath $run).GetValue('BopoMolaMiniHost')) {
        throw 'Unexpected Mini logon entry'
    }
}

function Invoke-Setup([string]$File, [int]$ExpectedExitCode = 0) {
    $process = Start-Process -FilePath $File -WindowStyle Hidden -Wait -PassThru -ArgumentList @(
        '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/RESTARTEXITCODE=3010'
    )
    if ($process.ExitCode -ne $ExpectedExitCode) { throw "$File exited with $($process.ExitCode), expected $ExpectedExitCode" }
}

function Assert-Installed([switch]$CheckRerank) {
    Assert-NoPendingInstallFiles
    foreach ($key in $servers.Keys) {
        $registered = (Get-Item -LiteralPath "$key\InprocServer32").GetValue('')
        if ($registered -ne (Join-Path $app $servers[$key])) { throw "Incorrect COM server: $key" }
    }
    foreach ($path in $tip, $uninstall) {
        if (-not (Test-Path -LiteralPath $path)) { throw "Missing registration: $path" }
    }
    if ((Get-Item -LiteralPath $run).GetValue('BopoMolaMiniHost') -ne ('"{0}\bopomola-mini-host.exe" --resident --logon' -f $app)) {
        throw 'Incorrect Mini logon entry'
    }
    $displayVersion = (Get-Item -LiteralPath $uninstall).GetValue('DisplayVersion')
    if (-not $displayVersion -or $displayVersion -eq '0.0.0') {
        throw "Invalid DisplayVersion: '$displayVersion'"
    }
    if ($env:SHANJIE_VERSION -and $displayVersion -ne $env:SHANJIE_VERSION) {
        throw "DisplayVersion mismatch: expected '$env:SHANJIE_VERSION', got '$displayVersion'"
    }
    foreach ($required in @('models.tsv', 'lexicon\lexicon-core.sjlx', 'lexicon\predidx-core.sjpi', 'lexicon\packs-default.sjpk')) {
        $path = Join-Path $app "data\$required"
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing installed data file: $path" }
    }
    foreach ($unexpected in @(
            'opencc\SHA256SUMS',
            'opencc\TWVariants.txt',
            'lexicon\tw-conv.tsv',
            'lexicon\chewing-symbols.dat',
            'lexicon\mcbpmf-data.txt',
            'lexicon\overlay-add.tsv',
            'lexicon\sandhi-add.tsv',
            'lexicon\names-add.tsv',
            'lexicon\digits.tsv'
        )) {
        $path = Join-Path $app "data\$unexpected"
        if (Test-Path -LiteralPath $path) { throw "Unexpected build-time data file installed: $path" }
    }
    foreach ($requiredNotice in @('upstream-1.4.0\data.md', 'THIRD-PARTY-RUST-NOTICES.txt', 'oneDNN-LICENSE.txt', 'oneDNN-THIRD-PARTY-PROGRAMS.txt')) {
        $path = Join-Path $app "LICENSES\$requiredNotice"
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing required license file: $path" }
    }
    $dist = (Resolve-Path "$PSScriptRoot\..\dist").Path
    foreach ($file in Get-ChildItem -LiteralPath $dist -File -Recurse) {
        $dest = Join-Path $app ([IO.Path]::GetRelativePath($dist, $file.FullName))
        if ((Get-Item -LiteralPath $dest).Length -ne $file.Length) { throw "Incorrect size: $dest" }
    }
    if ($CheckRerank) {
        $previousInstallDir = $env:BOPOMOLA_TEST_INSTALL_DIR
        try {
            $env:BOPOMOLA_TEST_INSTALL_DIR = $app
            $result = & cargo test --locked --release -p bopomola-engine --test models -- --ignored --exact installed_onednn_rerank --nocapture
            $result | Write-Host
            if ($LASTEXITCODE -ne 0 -or -not ($result -match '^test result: ok\. 1 passed;')) {
                throw 'Installed oneDNN rerank check failed or did not run'
            }
        } finally {
            $env:BOPOMOLA_TEST_INSTALL_DIR = $previousInstallDir
        }
    }
}

function Invoke-WithLoadedTips([string[]]$Dlls, [scriptblock]$Action) {
    $load = {
        $ErrorActionPreference = 'Stop'
        Add-Type -Name Tip -Namespace Test -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
public static extern System.IntPtr LoadLibrary(string path);
'@
        if ([Test.Tip]::LoadLibrary($env:MINI_TEST_DLL) -eq [IntPtr]::Zero) { throw 'Cannot load TIP' }
        [Console]::WriteLine('loaded')
        [Console]::ReadLine() | Out-Null
    }
    $holders = @()
    try {
        foreach ($dll in $Dlls) {
            $system = if ($dll -eq 'bopomola_mini_tip32.dll') { 'SysWOW64' } else { 'System32' }
            $info = [Diagnostics.ProcessStartInfo]::new("$env:SystemRoot\$system\WindowsPowerShell\v1.0\powershell.exe")
            $info.UseShellExecute = $false
            $info.CreateNoWindow = $true
            $info.RedirectStandardInput = $true
            $info.RedirectStandardOutput = $true
            $info.Environment['MINI_TEST_DLL'] = Join-Path $app $dll
            foreach ($arg in '-NoProfile', '-NonInteractive', '-Command', $load.ToString()) {
                $info.ArgumentList.Add($arg)
            }
            $holder = [Diagnostics.Process]::Start($info)
            $holders += $holder
            $ready = $holder.StandardOutput.ReadLineAsync()
            if (-not $ready.Wait(30000) -or $ready.Result -ne 'loaded') { throw "Failed to hold $dll" }
        }
        & $Action
        foreach ($holder in $holders) {
            if ($holder.HasExited) { throw 'TIP holder exited during setup' }
        }
    } finally {
        foreach ($holder in $holders) {
            $holder.StandardInput.Close()
            if (-not $holder.WaitForExit(10000)) { $holder.Kill() }
            $holder.Dispose()
        }
    }
}

if ($env:GITHUB_ACTIONS -ne 'true' -or $env:RUNNER_OS -ne 'Windows') {
    throw 'Only run on an isolated Windows Actions runner'
}
Assert-NotInstalled
New-Item -ItemType Directory -Path $app | Out-Null
Invoke-Setup $Installer
Assert-Installed

$obsolete = Join-Path $app 'data\obsolete.tsv'
New-Item -ItemType File -Path $obsolete | Out-Null
$tip64 = 'bopomola_mini_tip.dll'
$tip32 = 'bopomola_mini_tip32.dll'
$legacy = "$tip64.old-previous"
Copy-Item -LiteralPath "$app\$tip64" -Destination "$app\$legacy"
Invoke-WithLoadedTips @($tip64, $tip32, $legacy) {
    Invoke-Setup $Installer
    Assert-Installed -CheckRerank
    if (Test-Path -LiteralPath "$app\$legacy") { throw 'Upgrade retained a locked legacy DLL' }
}
if (Test-Path -LiteralPath $obsolete) { throw 'Upgrade retained obsolete data' }

$uninstaller = Join-Path $app 'unins000.exe'
foreach ($dlls in @($tip64, $tip32, @($tip64, $tip32))) {
    $retired = @(Get-ChildItem -LiteralPath $env:ProgramFiles -Filter 'is-??????????.BopoMolaMini.pending' -Directory)
    Invoke-WithLoadedTips $dlls {
        Invoke-Setup $uninstaller
        Assert-NotInstalled
        foreach ($dir in $retired) {
            if (Test-Path -LiteralPath $dir.FullName) { throw "Released backup survived the next uninstall: $dir" }
        }
        Invoke-Setup $Installer
        Assert-Installed
    }
}
Invoke-Setup $uninstaller
Assert-NotInstalled

Invoke-Setup $Installer
$locked = Join-Path $app $tip64
$handle = [IO.File]::Open($locked, 'Open', 'Read', 'Read')
try {
    Invoke-Setup $uninstaller
    if ($locked -notin (Get-PendingPaths)) { throw 'Missing restart fallback for non-renamable TIP' }
} finally {
    $handle.Dispose()
}
Invoke-Setup $Installer -ExpectedExitCode 8

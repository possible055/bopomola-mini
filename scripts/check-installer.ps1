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

function Assert-NotInstalled {
    foreach ($path in @($app, $tip, $uninstall) + $servers.Keys) {
        if (Test-Path -LiteralPath $path) { throw "Unexpected installation state: $path" }
    }
    if ($null -ne (Get-Item -LiteralPath $run).GetValue('BopoMolaMiniHost')) {
        throw 'Unexpected Mini logon entry'
    }
}

function Invoke-Setup([string]$File) {
    $process = Start-Process -FilePath $File -WindowStyle Hidden -Wait -PassThru -ArgumentList @(
        '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/RESTARTEXITCODE=3010'
    )
    if ($process.ExitCode -ne 0) { throw "$File exited with $($process.ExitCode)" }
}

function Assert-Installed([switch]$CheckRerank) {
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
    foreach ($unexpected in @(
            'opencc\SHA256SUMS',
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
    foreach ($requiredNotice in @('colloquial-attribution.tsv', 'THIRD-PARTY-RUST-NOTICES.txt', 'oneDNN-LICENSE.txt', 'oneDNN-THIRD-PARTY-PROGRAMS.txt')) {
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

if ($env:GITHUB_ACTIONS -ne 'true' -or $env:RUNNER_OS -ne 'Windows') {
    throw 'Only run on an isolated Windows Actions runner'
}
Assert-NotInstalled
Invoke-Setup $Installer
Assert-Installed

$obsolete = Join-Path $app 'data\obsolete.tsv'
New-Item -ItemType File -Path $obsolete | Out-Null
Invoke-Setup $Installer
Assert-Installed -CheckRerank
if (Test-Path -LiteralPath $obsolete) { throw 'Upgrade retained obsolete data' }

Invoke-Setup (Join-Path $app 'unins000.exe')
Assert-NotInstalled

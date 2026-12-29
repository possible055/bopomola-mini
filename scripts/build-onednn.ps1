#requires -Version 7.0
<#
.SYNOPSIS
    Builds the product DLL or a separate benchmark DLL with both AVX2 and AVX-512 kernels.
.DESCRIPTION
    Downloads and verifies oneDNN v3.14.2 source tarball against its pinned SHA-256, compiles a
    minimal sequential inference MATMUL DLL with static MSVC CRT (/MT) so no VC++ or OpenMP
    redistributable DLL is required, verifies DLL dependencies via dumpbin, and writes
    data\onednn\dnnl.dll plus data\onednn\dnnl.dll.sha256.
#>
param(
    [string]$LocalDll = "",
    [string]$SourceTarball = "",
    [string]$CmakeExe = "",
    [string]$NinjaExe = "",
    [switch]$Force,
    [switch]$Benchmark
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if ($Benchmark -and $LocalDll) { throw '-Benchmark requires a source build.' }
$isa = if ($Benchmark) { 'AVX512' } else { 'AVX2' }
$outDir = Join-Path $root $(if ($Benchmark) { 'target\onednn-bench' } else { 'data\onednn' })
$outDll = Join-Path $outDir 'dnnl.dll'
$outSha = Join-Path $outDir 'dnnl.dll.sha256'
$outProv = Join-Path $outDir 'dnnl.dll.provenance.json'

$version = '3.14.2'
$tarballUrl = "https://github.com/uxlfoundation/oneDNN/archive/refs/tags/v$version.tar.gz"
$tarballSha256 = 'ed509c84b9d73bacabff00e6aaedbde570568e26dedb129030fee9c8c196f168'

function Get-Sha256Lower([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Find-VsInstall {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $install = & $vswhere -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if (-not $install) {
            $install = & $vswhere -latest -prerelease -products * -property installationPath
        }
        $first = @($install | Where-Object { $_ }) | Select-Object -First 1
        if ($first -and (Test-Path -LiteralPath $first -PathType Container)) {
            return $first
        }
    }
    foreach ($rootDir in @($env:ProgramFiles, ${env:ProgramFiles(x86)})) {
        if (-not $rootDir) { continue }
        foreach ($ver in @('18', '2022')) {
            foreach ($ed in @('Enterprise', 'Professional', 'Community', 'BuildTools')) {
                $dir = Join-Path $rootDir "Microsoft Visual Studio\$ver\$ed"
                if ((Test-Path -LiteralPath (Join-Path $dir 'VC\Auxiliary\Build\vcvars64.bat') -PathType Leaf) -or
                    (Test-Path -LiteralPath (Join-Path $dir 'Common7\Tools\VsDevCmd.bat') -PathType Leaf)) {
                    return $dir
                }
            }
        }
    }
    return $null
}

function Find-VcVarsCmd {
    $install = Find-VsInstall
    if ($install) {
        $bat = Join-Path $install 'VC\Auxiliary\Build\vcvars64.bat'
        if (Test-Path -LiteralPath $bat -PathType Leaf) {
            return "`"$bat`""
        }
        $devCmd = Join-Path $install 'Common7\Tools\VsDevCmd.bat'
        if (Test-Path -LiteralPath $devCmd -PathType Leaf) {
            $toolsVerFile = Join-Path $install 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt'
            $verArg = ''
            if (-not (Test-Path -LiteralPath $toolsVerFile -PathType Leaf)) {
                $msvcDir = Join-Path $install 'VC\Tools\MSVC'
                $verDir = Get-ChildItem -LiteralPath $msvcDir -Directory -ErrorAction SilentlyContinue |
                    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'bin\Hostx64\x64\cl.exe') -PathType Leaf } |
                    Sort-Object Name -Descending | Select-Object -First 1
                if ($verDir -and $verDir.Name -match '^(\d+\.\d+)') {
                    $verArg = " -vcvars_ver=$($Matches[1])"
                }
            }
            return "`"$devCmd`" -arch=amd64 -host_arch=amd64$verArg"
        }
    }
    throw 'Visual Studio x64 C++ Build Tools (vcvars64.bat or VsDevCmd.bat) not found.'
}

function Find-Dumpbin([string]$VsInstall) {
    $found = Get-Command dumpbin -ErrorAction SilentlyContinue
    if ($found) { return $found.Source }
    if ($VsInstall) {
        $msvcDir = Join-Path $VsInstall 'VC\Tools\MSVC'
        $exe = Get-ChildItem -LiteralPath $msvcDir -Filter dumpbin.exe -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match '\\Host[xX]64\\x64\\dumpbin\.exe$' } |
            Sort-Object FullName -Descending | Select-Object -First 1
        if ($exe) { return $exe.FullName }
    }
    throw 'dumpbin.exe not found in Visual Studio C++ Build Tools.'
}

function Test-OneDnnDll([string]$DllPath, [string]$DumpbinExe, [switch]$RequireMinimalDeps) {
    $headers = & $DumpbinExe /nologo /headers $DllPath
    if ($LASTEXITCODE -ne 0) {
        throw "dumpbin /headers failed for $DllPath"
    }
    if (-not ($headers -match '8664 machine \(x64\)')) {
        throw "Expected x64 (0x8664) PE machine header in $DllPath"
    }

    $exports = & $DumpbinExe /nologo /exports $DllPath
    if ($LASTEXITCODE -ne 0) {
        throw "dumpbin /exports failed for $DllPath"
    }
    foreach ($sym in @('dnnl_sgemm', 'dnnl_version')) {
        if (-not ($exports -match "\b$sym\b")) {
            throw "Required export '$sym' not found in $DllPath"
        }
    }

    $depsOut = & $DumpbinExe /nologo /dependents $DllPath
    if ($LASTEXITCODE -ne 0) {
        throw "dumpbin /dependents failed for $DllPath"
    }
    $forbidden = @('VCOMP140', 'VCRUNTIME140', 'MSVCP140', 'CONCRT140', 'LIBIOMP5', 'LIBOMP')
    $deps = @()
    $inDeps = $false
    foreach ($line in $depsOut) {
        if ($line -match 'Image has the following dependencies:') {
            $inDeps = $true
            continue
        }
        if ($inDeps -and $line -match '^\s*Summary\s*$') {
            break
        }
        if ($inDeps -and $line -match '^\s+([A-Za-z0-9._-]+\.dll)\s*$') {
            $dep = $Matches[1]
            $deps += $dep
            foreach ($bad in $forbidden) {
                if ($dep -match $bad) {
                    throw "Unexpected runtime dependency in $DllPath : $dep"
                }
            }
        }
    }
    if ($deps.Count -eq 0) {
        throw "Could not parse PE dependencies for $DllPath"
    }
    if ($RequireMinimalDeps) {
        $extra = @($deps | Where-Object { $_.ToUpperInvariant() -ne 'KERNEL32.DLL' })
        if ($extra.Count -gt 0) {
            throw "Expected only KERNEL32.dll dependency in source-built $DllPath, got: $($deps -join ', ')"
        }
    }
}

function Write-Provenance([string]$Origin, [string]$Ver, [string]$TarSha, [string]$DllSha) {
    $prov = [ordered]@{
        origin = $Origin
        version = $Ver
        tarball_sha256 = $TarSha
        dll_sha256 = $DllSha
        max_isa = if ($Origin -eq 'source') { $isa } else { $null }
    } | ConvertTo-Json
    Set-Content -LiteralPath $outProv -Value ($prov + "`n") -Encoding ascii -NoNewline
}

New-Item -ItemType Directory -Path $outDir -Force | Out-Null
$vsInstall = Find-VsInstall
$dumpbinExe = Find-Dumpbin $vsInstall

if ($LocalDll -ne '') {
    if (-not (Test-Path -LiteralPath $LocalDll -PathType Leaf)) {
        throw "Missing -LocalDll file: $LocalDll"
    }
    Test-OneDnnDll $LocalDll $dumpbinExe
    Copy-Item -LiteralPath $LocalDll -Destination $outDll -Force
    $hash = Get-Sha256Lower $outDll
    Set-Content -LiteralPath $outSha -Value "$hash  dnnl.dll" -Encoding ascii -NoNewline
    Write-Provenance 'local-experimental' 'unverified' '' $hash
    Write-Host "[WARN] Staged experimental local DLL $outDll ($((Get-Item $outDll).Length) bytes, sha256=$hash). Pass -AllowExperimentalOneDnn to scripts\build.ps1 for local testing."
    return
}

if (-not $Force -and $SourceTarball -eq '' -and
    (Test-Path -LiteralPath $outDll -PathType Leaf) -and
    (Test-Path -LiteralPath $outSha -PathType Leaf) -and
    (Test-Path -LiteralPath $outProv -PathType Leaf)) {
    $wantSha = (((Get-Content -LiteralPath $outSha -Raw).Trim()) -split '\s+')[0].ToLowerInvariant()
    $gotSha = Get-Sha256Lower $outDll
    $prov = try { Get-Content -LiteralPath $outProv -Raw | ConvertFrom-Json } catch { $null }
    if ($gotSha -eq $wantSha -and $prov -and
        $prov.origin -eq 'source' -and
        (-not $Benchmark -or $prov.max_isa -eq $isa) -and
        $prov.version -eq $version -and
        $prov.tarball_sha256 -and $prov.tarball_sha256.ToLowerInvariant() -eq $tarballSha256 -and
        $prov.dll_sha256 -and $prov.dll_sha256.ToLowerInvariant() -eq $gotSha) {
        Test-OneDnnDll $outDll $dumpbinExe -RequireMinimalDeps
        Write-Host "[OK]   $outDll (verified)"
        return
    }
}

$vcVars = Find-VcVarsCmd

if ($CmakeExe -eq '') {
    $found = Get-Command cmake -ErrorAction SilentlyContinue
    if ($found) {
        $CmakeExe = $found.Source
    } else {
        $candidates = @("${env:ProgramFiles}\CMake\bin\cmake.exe")
        if ($vsInstall) {
            $candidates += (Join-Path $vsInstall 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe')
        }
        $localRoot = Join-Path $root 'local'
        if (Test-Path -LiteralPath $localRoot -PathType Container) {
            $candidates += @(Get-ChildItem -LiteralPath $localRoot -Filter cmake.exe -Recurse -File -ErrorAction SilentlyContinue |
                Sort-Object FullName -Descending | Select-Object -ExpandProperty FullName)
        }
        $CmakeExe = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1
    }
}
if (-not $CmakeExe -or -not (Test-Path -LiteralPath $CmakeExe -PathType Leaf)) {
    throw 'cmake.exe not found. Install CMake or pass -CmakeExe <path>.'
}

if ($NinjaExe -eq '') {
    $found = Get-Command ninja -ErrorAction SilentlyContinue
    if ($found) {
        $NinjaExe = $found.Source
    } else {
        $ninjaCandidates = @()
        if ($vsInstall) {
            $ninjaCandidates += (Join-Path $vsInstall 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe')
        }
        $localRoot = Join-Path $root 'local'
        if (Test-Path -LiteralPath $localRoot -PathType Container) {
            $ninjaCandidates += @(Get-ChildItem -LiteralPath $localRoot -Filter ninja.exe -Recurse -File -ErrorAction SilentlyContinue |
                Sort-Object FullName -Descending | Select-Object -ExpandProperty FullName)
        }
        $NinjaExe = $ninjaCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1
    }
}

$work = Join-Path $root $(if ($Benchmark) { 'target\onednn-bench-build' } else { 'target\onednn-build' })
$srcRoot = Join-Path $work 'src'
$bldDir = Join-Path $work 'build'
New-Item -ItemType Directory -Path $work, $srcRoot -Force | Out-Null

if ($SourceTarball -eq '') {
    $SourceTarball = Join-Path $root "target\onednn-build\oneDNN-v$version.tar.gz"
    if (-not (Test-Path -LiteralPath $SourceTarball -PathType Leaf)) {
        New-Item -ItemType Directory -Path (Split-Path $SourceTarball) -Force | Out-Null
        Write-Host "[GET]  $tarballUrl"
        Invoke-WebRequest -Uri $tarballUrl -OutFile $SourceTarball
    }
}
$gotSrcSha = Get-Sha256Lower $SourceTarball
if ($gotSrcSha -ne $tarballSha256) {
    throw "oneDNN source tarball SHA-256 mismatch: expected $tarballSha256, got $gotSrcSha"
}
Write-Host "[OK]   oneDNN v$version source verified ($gotSrcSha)"

$srcDir = Join-Path $srcRoot "oneDNN-$version"
if (Test-Path -LiteralPath $srcDir) {
    Remove-Item -LiteralPath $srcDir -Recurse -Force
}
if (Test-Path -LiteralPath $bldDir) {
    Remove-Item -LiteralPath $bldDir -Recurse -Force
}
& tar -xzf $SourceTarball -C $srcRoot
if ($LASTEXITCODE -ne 0) { throw "tar failed extracting $SourceTarball" }

$genArgs = if ($NinjaExe -and (Test-Path -LiteralPath $NinjaExe -PathType Leaf)) {
    "-G Ninja -DCMAKE_MAKE_PROGRAM=`"$NinjaExe`""
} else {
    '-G "NMake Makefiles"'
}

$buildBat = Join-Path $work 'run-cmake.cmd'
$batLines = @(
    '@echo off',
    "call $vcVars",
    'if errorlevel 1 exit /b %errorlevel%',
    ("`"$CmakeExe`" -S `"$srcDir`" -B `"$bldDir`" $genArgs " +
        '-DCMAKE_BUILD_TYPE=Release ' +
        '-DCMAKE_POLICY_DEFAULT_CMP0091=NEW ' +
        '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ' +
        '"-DCMAKE_SHARED_LINKER_FLAGS=/machine:x64 /guard:cf /CETCOMPAT /DEBUG /OPT:REF /OPT:ICF" ' +
        '-DONEDNN_CPU_RUNTIME=SEQ ' +
        '-DONEDNN_GPU_RUNTIME=NONE ' +
        "-DONEDNN_ENABLE_GEMM_KERNELS_ISA=$isa " +
        "-DONEDNN_ENABLE_PRIMITIVE_CPU_ISA=$isa " +
        '-DONEDNN_ENABLE_MAX_CPU_ISA=ON ' +
        '-DONEDNN_ENABLE_PRIMITIVE=MATMUL ' +
        '-DONEDNN_ENABLE_WORKLOAD=INFERENCE ' +
        '-DONEDNN_BUILD_GRAPH=OFF ' +
        '-DONEDNN_BUILD_TESTS=OFF ' +
        '-DONEDNN_BUILD_EXAMPLES=OFF ' +
        '-DONEDNN_ENABLE_JIT_PROFILING=OFF ' +
        '-DONEDNN_ENABLE_ITT_TASKS=OFF ' +
        '-DONEDNN_VERBOSE=OFF'),
    'if errorlevel 1 exit /b %errorlevel%',
    "`"$CmakeExe`" --build `"$bldDir`" --target dnnl",
    'exit /b %errorlevel%'
)
Set-Content -LiteralPath $buildBat -Value ($batLines -join "`r`n") -Encoding ascii

& cmd.exe /c "`"$buildBat`""
if ($LASTEXITCODE -ne 0) {
    throw "oneDNN build failed with exit code $LASTEXITCODE"
}

$builtDll = Join-Path $bldDir 'src\dnnl.dll'
if (-not (Test-Path -LiteralPath $builtDll -PathType Leaf)) {
    throw "Expected built DLL not found: $builtDll"
}
Test-OneDnnDll $builtDll $dumpbinExe -RequireMinimalDeps
Copy-Item -LiteralPath $builtDll -Destination $outDll -Force
$hash = Get-Sha256Lower $outDll
Set-Content -LiteralPath $outSha -Value "$hash  dnnl.dll" -Encoding ascii -NoNewline
Write-Provenance 'source' $version $tarballSha256 $hash
Write-Host "[OK]   Built $outDll ($((Get-Item $outDll).Length) bytes, sha256=$hash)"

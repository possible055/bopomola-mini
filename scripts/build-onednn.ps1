#requires -Version 7.0
<#
.SYNOPSIS
    Builds or stages the slim static-CRT oneDNN v3.14.2 x64 DLL (Option B) into data\onednn\dnnl.dll.
.DESCRIPTION
    Downloads and verifies oneDNN v3.14.2 source tarball against its pinned SHA-256, compiles a
    minimal sequential AVX2 inference MATMUL DLL with static MSVC CRT (/MT) so no VC++ or OpenMP
    redistributable DLL is required, verifies DLL dependencies via dumpbin, and writes
    data\onednn\dnnl.dll plus data\onednn\dnnl.dll.sha256.
#>
param(
    [string]$LocalDll = "",
    [string]$SourceTarball = "",
    [string]$CmakeExe = "",
    [string]$NinjaExe = ""
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $root 'data\onednn'
$outDll = Join-Path $outDir 'dnnl.dll'
$outSha = Join-Path $outDir 'dnnl.dll.sha256'
$outProv = Join-Path $outDir 'dnnl.dll.provenance.json'

$version = '3.14.2'
$tarballUrl = "https://github.com/uxlfoundation/oneDNN/archive/refs/tags/v$version.tar.gz"
$tarballSha256 = 'ed509c84b9d73bacabff00e6aaedbde570568e26dedb129030fee9c8c196f168'

function Get-Sha256Lower([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Find-VcVars64 {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($install) {
            $bat = Join-Path $install 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path -LiteralPath $bat -PathType Leaf) { return $bat }
        }
    }
    foreach ($ed in @('Enterprise', 'Professional', 'Community', 'BuildTools')) {
        $bat = "${env:ProgramFiles}\Microsoft Visual Studio\2022\$ed\VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path -LiteralPath $bat -PathType Leaf) { return $bat }
    }
    throw 'Visual Studio 2022 x64 C++ Build Tools (vcvars64.bat) not found.'
}

function Test-OneDnnDll([string]$DllPath, [string]$VcVars, [switch]$RequireMinimalDeps) {
    $headers = cmd.exe /c "`"$VcVars`" >nul && dumpbin /nologo /headers `"$DllPath`""
    if ($LASTEXITCODE -ne 0) {
        throw "dumpbin /headers failed for $DllPath"
    }
    if (-not ($headers -match '8664 machine \(x64\)')) {
        throw "Expected x64 (0x8664) PE machine header in $DllPath"
    }

    $exports = cmd.exe /c "`"$VcVars`" >nul && dumpbin /nologo /exports `"$DllPath`""
    if ($LASTEXITCODE -ne 0) {
        throw "dumpbin /exports failed for $DllPath"
    }
    foreach ($sym in @('dnnl_sgemm', 'dnnl_version')) {
        if (-not ($exports -match "\b$sym\b")) {
            throw "Required export '$sym' not found in $DllPath"
        }
    }

    $depsOut = cmd.exe /c "`"$VcVars`" >nul && dumpbin /nologo /dependents `"$DllPath`""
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
    } | ConvertTo-Json
    Set-Content -LiteralPath $outProv -Value ($prov + "`n") -Encoding ascii -NoNewline
}

New-Item -ItemType Directory -Path $outDir -Force | Out-Null
$vcVars = Find-VcVars64

if ($LocalDll -ne '') {
    if (-not (Test-Path -LiteralPath $LocalDll -PathType Leaf)) {
        throw "Missing -LocalDll file: $LocalDll"
    }
    Test-OneDnnDll $LocalDll $vcVars
    Copy-Item -LiteralPath $LocalDll -Destination $outDll -Force
    $hash = Get-Sha256Lower $outDll
    Set-Content -LiteralPath $outSha -Value "$hash  dnnl.dll" -Encoding ascii -NoNewline
    Write-Provenance 'local-experimental' 'unverified' '' $hash
    Write-Host "[WARN] Staged experimental local DLL $outDll ($((Get-Item $outDll).Length) bytes, sha256=$hash). Pass -AllowExperimentalOneDnn to scripts\build.ps1 for local testing."
    return
}

if ($CmakeExe -eq '') {
    $found = Get-Command cmake -ErrorAction SilentlyContinue
    if ($found) { $CmakeExe = $found.Source } else {
        $localCmake = Join-Path $root 'local\tools\cmake-3.31.6-windows-x86_64\bin\cmake.exe'
        if (Test-Path -LiteralPath $localCmake -PathType Leaf) { $CmakeExe = $localCmake }
    }
}
if (-not $CmakeExe -or -not (Test-Path -LiteralPath $CmakeExe -PathType Leaf)) {
    throw 'cmake.exe not found. Install CMake or pass -CmakeExe <path>.'
}

if ($NinjaExe -eq '') {
    $found = Get-Command ninja -ErrorAction SilentlyContinue
    if ($found) { $NinjaExe = $found.Source } else {
        $localNinja = Join-Path $root 'local\tools\ninja.exe'
        if (Test-Path -LiteralPath $localNinja -PathType Leaf) { $NinjaExe = $localNinja }
    }
}

$work = Join-Path $root 'target\onednn-build'
$srcRoot = Join-Path $work 'src'
$bldDir = Join-Path $work 'build'
New-Item -ItemType Directory -Path $work, $srcRoot -Force | Out-Null

if ($SourceTarball -eq '') {
    $SourceTarball = Join-Path $work "oneDNN-v$version.tar.gz"
    if (-not (Test-Path -LiteralPath $SourceTarball -PathType Leaf)) {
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

$cmakeCmd = "`"$vcVars`" && `"$CmakeExe`" -S `"$srcDir`" -B `"$bldDir`" $genArgs " +
    '-DCMAKE_BUILD_TYPE=Release ' +
    '-DCMAKE_POLICY_DEFAULT_CMP0091=NEW ' +
    '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ' +
    '"-DCMAKE_SHARED_LINKER_FLAGS=/machine:x64 /guard:cf /CETCOMPAT /DEBUG /OPT:REF /OPT:ICF" ' +
    '-DONEDNN_CPU_RUNTIME=SEQ ' +
    '-DONEDNN_GPU_RUNTIME=NONE ' +
    '-DONEDNN_ENABLE_GEMM_KERNELS_ISA=AVX2 ' +
    '-DONEDNN_ENABLE_PRIMITIVE_CPU_ISA=AVX2 ' +
    '-DONEDNN_ENABLE_PRIMITIVE=MATMUL ' +
    '-DONEDNN_ENABLE_WORKLOAD=INFERENCE ' +
    '-DONEDNN_BUILD_GRAPH=OFF ' +
    '-DONEDNN_BUILD_TESTS=OFF ' +
    '-DONEDNN_BUILD_EXAMPLES=OFF ' +
    '-DONEDNN_ENABLE_JIT_PROFILING=OFF ' +
    '-DONEDNN_ENABLE_ITT_TASKS=OFF ' +
    '-DONEDNN_VERBOSE=OFF ' +
    "&& `"$CmakeExe`" --build `"$bldDir`" --target dnnl"

cmd.exe /c $cmakeCmd
if ($LASTEXITCODE -ne 0) {
    throw "oneDNN build failed with exit code $LASTEXITCODE"
}

$builtDll = Join-Path $bldDir 'src\dnnl.dll'
if (-not (Test-Path -LiteralPath $builtDll -PathType Leaf)) {
    throw "Expected built DLL not found: $builtDll"
}
Test-OneDnnDll $builtDll $vcVars -RequireMinimalDeps
Copy-Item -LiteralPath $builtDll -Destination $outDll -Force
$hash = Get-Sha256Lower $outDll
Set-Content -LiteralPath $outSha -Value "$hash  dnnl.dll" -Encoding ascii -NoNewline
Write-Provenance 'source' $version $tarballSha256 $hash
Write-Host "[OK]   Built $outDll ($((Get-Item $outDll).Length) bytes, sha256=$hash)"

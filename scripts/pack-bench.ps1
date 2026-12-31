#requires -Version 7.0
param(
    [string]$OutDir = 'build\bench-kit',
    [ValidateSet('all', 'engine', 'typing')]
    [string]$Target = 'all',
    [string[]]$Datasets = @(),
    [string]$LocalModelDir = '',
    [switch]$SkipOneDnn,
    [switch]$UseProductOneDnn,
    [switch]$AllowExperimentalOneDnn,
    [switch]$SkipBuild,
    [switch]$External,
    [switch]$CompareUpstream
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$root = Split-Path -Parent $PSScriptRoot
if ($CompareUpstream) {
    if ($SkipBuild) { throw '-CompareUpstream requires a fresh build.' }
    $External = $true
    if (-not $PSBoundParameters.ContainsKey('OutDir')) { $OutDir = 'build\bench-kit-versions' }
}
if ($External) {
    if ($Datasets.Count) { throw '-External builds the pinned evaluation suite; omit -Datasets.' }
    if (-not $CompareUpstream -and -not $PSBoundParameters.ContainsKey('OutDir')) { $OutDir = 'build\bench-kit-formal' }
}
$outPath = if ([IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $root $OutDir }
$cargoTarget = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root 'target' }
$typingTarget = Join-Path $cargoTarget 'typing-bench'
$includeEngine = $Target -in @('all', 'engine')
$includeTyping = $Target -in @('all', 'typing')
$benchmarkDll = -not ($UseProductOneDnn -or $AllowExperimentalOneDnn)
$dllDir = Join-Path $root $(if ($benchmarkDll) { 'target\onednn-bench' } else { 'data\onednn' })
$expectedOneDnnVersion = '3.14.2'
$expectedOneDnnTarballSha256 = 'ed509c84b9d73bacabff00e6aaedbde570568e26dedb129030fee9c8c196f168'

function Invoke-Checked([string]$Exe, [string[]]$ArgsList) {
    Write-Host "[RUN]  $Exe $($ArgsList -join ' ')"
    & $Exe @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "$Exe failed with exit code $LASTEXITCODE"
    }
}

function Get-Sha256Lower([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Write-Utf8Lf([string]$Path, [string]$Text) {
    $normalized = ($Text -replace "`r`n", "`n")
    if (-not $normalized.EndsWith("`n")) { $normalized += "`n" }
    [IO.File]::WriteAllText($Path, $normalized, [Text.UTF8Encoding]::new($false))
}

function Test-BenchIdentity([string]$Path, [string]$Marker) {
    $bytes = [IO.File]::ReadAllBytes($Path)
    $needle = [Text.Encoding]::ASCII.GetBytes($Marker)
    for ($i = 0; $i -le $bytes.Length - $needle.Length; $i++) {
        $match = $true
        for ($j = 0; $j -lt $needle.Length; $j++) {
            if ($bytes[$i + $j] -ne $needle[$j]) { $match = $false; break }
        }
        if ($match) { return }
    }
    throw "$Path is missing benchmark identity marker '$Marker'"
}

function Get-VerifiedOneDnnDll([bool]$AllowExperimental) {
    $onednnSrc = Join-Path $dllDir 'dnnl.dll'
    $onednnSha = Join-Path $dllDir 'dnnl.dll.sha256'
    $onednnProv = Join-Path $dllDir 'dnnl.dll.provenance.json'
    if (-not (Test-Path -LiteralPath $onednnSrc -PathType Leaf)) {
        throw "Missing $onednnSrc (omit -SkipBuild to build the DLL or pass -SkipOneDnn)"
    }
    if (-not (Test-Path -LiteralPath $onednnSha -PathType Leaf) -or -not (Test-Path -LiteralPath $onednnProv -PathType Leaf)) {
        throw "Missing checksum or provenance for $onednnSrc (rebuild with scripts\build-onednn.ps1)"
    }
    $want = (((Get-Content -LiteralPath $onednnSha -Raw).Trim()) -split '\s+')[0].ToLowerInvariant()
    $got = Get-Sha256Lower $onednnSrc
    if ($got -ne $want) {
        throw "SHA-256 mismatch for $onednnSrc : expected $want, got $got"
    }
    $prov = Get-Content -LiteralPath $onednnProv -Raw | ConvertFrom-Json
    if (-not $prov.dll_sha256 -or $prov.dll_sha256.ToLowerInvariant() -ne $got) {
        throw "Provenance SHA-256 mismatch for $onednnSrc"
    }
    if ($prov.origin -eq 'source') {
        if ($benchmarkDll -and $prov.max_isa -ne 'AVX512') {
            throw "Expected the AVX-512 benchmark build of oneDNN"
        }
        if ($prov.version -ne $expectedOneDnnVersion -or
            -not $prov.tarball_sha256 -or
            $prov.tarball_sha256.ToLowerInvariant() -ne $expectedOneDnnTarballSha256) {
            throw "oneDNN provenance version/tarball mismatch in $onednnProv"
        }
    } elseif ($prov.origin -eq 'local-experimental') {
        if (-not $AllowExperimental) {
            throw "Refusing experimental local oneDNN DLL without -AllowExperimentalOneDnn"
        }
    } else {
        throw "Unknown oneDNN provenance origin '$($prov.origin)' in $onednnProv"
    }
    return $onednnSrc
}

Invoke-Checked 'pwsh' @('-NoProfile', '-NonInteractive', '-File', (Join-Path $PSScriptRoot 'verify-checksums.ps1'))

if (-not $SkipBuild) {
    $fetchArgs = @('-NoProfile', '-NonInteractive', '-File', (Join-Path $PSScriptRoot 'fetch-models.ps1'))
    if ($LocalModelDir -ne '') { $fetchArgs += @('-LocalDir', $LocalModelDir) }
    Invoke-Checked 'pwsh' $fetchArgs

    if (-not $SkipOneDnn) {
        if ($benchmarkDll) {
            Invoke-Checked 'pwsh' @('-NoProfile', '-NonInteractive', '-File', (Join-Path $PSScriptRoot 'build-onednn.ps1'), '-Benchmark')
        } elseif (-not (Test-Path -LiteralPath (Join-Path $dllDir 'dnnl.dll') -PathType Leaf)) {
            Invoke-Checked 'pwsh' @('-NoProfile', '-NonInteractive', '-File', (Join-Path $PSScriptRoot 'build-onednn.ps1'))
        }
    }

    Push-Location $root
    try {
        if ($includeEngine) {
            Invoke-Checked 'cargo' @(
                'build', '--locked', '--release',
                '-p', 'bopomola-engine',
                '--bin', 'shanjie-bench',
                '--bin', 'shanjie-eval',
                '--features', 'bench-isa'
            )
        } else {
            Invoke-Checked 'cargo' @(
                'build', '--locked', '--release',
                '-p', 'bopomola-engine',
                '--bin', 'shanjie-eval'
            )
        }
        if ($includeTyping) {
            Invoke-Checked 'cargo' @(
                'build', '--locked', '--release',
                '--target-dir', $typingTarget,
                '-p', 'bopomola-host',
                '-p', 'bopomola-tip',
                '-p', 'bopomola-typing-bench',
                '--features', 'bopomola-typing-bench/bench-identity'
            )
        }
    } finally {
        Pop-Location
    }
}

$dllSrc = $null
if (-not $SkipOneDnn) {
    $dllSrc = Get-VerifiedOneDnnDll $AllowExperimentalOneDnn.IsPresent
}

$benchExe = Join-Path $cargoTarget 'release\shanjie-bench.exe'
if ($includeEngine -and -not (Test-Path -LiteralPath $benchExe -PathType Leaf)) {
    throw "Missing binary: $benchExe"
}
$typingFiles = @('bopomola-mini-host.exe', 'bopomola_mini_tip.dll', 'typing-bench.exe')
if ($includeTyping) {
    foreach ($file in $typingFiles) {
        $p = Join-Path $typingTarget "release\$file"
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
            throw "Missing typing benchmark binary: $p"
        }
    }
    Test-BenchIdentity (Join-Path $typingTarget 'release\bopomola-mini-host.exe') 'bopomola-bench-'
    Test-BenchIdentity (Join-Path $typingTarget 'release\bopomola_mini_tip.dll') 'bopomola-bench-'
}

if (Test-Path -LiteralPath $outPath) {
    if ((Test-Path -LiteralPath (Join-Path $outPath 'results')) -or
        -not (Test-Path -LiteralPath (Join-Path $outPath 'manifest.json') -PathType Leaf)) {
        throw "Refusing to replace a directory with results or without a kit manifest. Use a new -OutDir."
    }
    Remove-Item -LiteralPath $outPath -Recurse -Force
}
$dstData = Join-Path $outPath 'data'
$dstDatasets = Join-Path $outPath 'datasets'
$dstScripts = Join-Path $outPath 'scripts'
$dstLicenses = Join-Path $outPath 'LICENSES'
New-Item -ItemType Directory -Path $outPath, $dstData, $dstScripts, $dstLicenses -Force | Out-Null
if ($External) {
    Invoke-Checked 'python' @('-B', (Join-Path $PSScriptRoot 'build-external-bench.py'), '--out', $dstDatasets)
} else {
    New-Item -ItemType Directory -Path $dstDatasets | Out-Null
}
if ($CompareUpstream) {
    foreach ($version in 'v1.3.2', 'v1.4.0') {
        Invoke-Checked 'pwsh' @('-NoProfile', '-NonInteractive', '-File', (Join-Path $PSScriptRoot 'upstream-bench.ps1'),
            '-Version', $version, '-OutDir', (Join-Path $outPath "upstream\$version"))
    }
    if ($includeEngine) {
        Invoke-Checked 'pwsh' @('-NoProfile', '-NonInteractive', '-File', (Join-Path $PSScriptRoot 'upstream-bench.ps1'),
            '-Version', 'v1.4.0', '-LegacyData', '-OutDir', (Join-Path $outPath 'upstream\control-140'))
    }
}

$stagedTargets = @()
if ($includeEngine) {
    Copy-Item -LiteralPath $benchExe -Destination (Join-Path $outPath 'shanjie-bench.exe') -Force
    $stagedTargets += 'engine'
}
if ($includeTyping) {
    foreach ($file in $typingFiles) {
        Copy-Item -LiteralPath (Join-Path $typingTarget "release\$file") -Destination (Join-Path $outPath $file) -Force
    }
    $stagedTargets += 'typing'
}
if ($dllSrc) {
    Copy-Item -LiteralPath $dllSrc -Destination (Join-Path $outPath 'dnnl.dll') -Force
    Write-Host "[COPY] Bundled verified dnnl.dll"
}

$modelList = Join-Path $root 'data\models.tsv'
$requiredLm = Get-Content -LiteralPath $modelList | ForEach-Object { ($_ -split '\t')[0] }
Copy-Item -LiteralPath $modelList -Destination $dstData

if (-not $SkipBuild) {
    $dstLex = Join-Path $dstData 'lexicon'
    $dstLm = Join-Path $dstData 'lm'
    $dstPacks = Join-Path $dstData 'packs'
    $dstOpencc = Join-Path $dstData 'opencc'
    New-Item -ItemType Directory -Path $dstLex, $dstLm, $dstPacks, $dstOpencc -Force | Out-Null

    $lexSrc = Join-Path $root 'data\lexicon'
    foreach ($name in @('variant-order.tsv', 'demote.tsv', 'rerank-protect.tsv', 'std-exempt.tsv')) {
        $src = Join-Path $lexSrc $name
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing required lexicon file: $src"
        }
        Copy-Item -LiteralPath $src -Destination (Join-Path $dstLex $name) -Force
    }
    foreach ($name in @('word-boost.tsv', 'english.tsv', 'mixed-words.tsv', 'english-next.tsv')) {
        $src = Join-Path $lexSrc $name
        if (Test-Path -LiteralPath $src -PathType Leaf) {
            Copy-Item -LiteralPath $src -Destination (Join-Path $dstLex $name) -Force
        }
    }

    $lmSrc = Join-Path $root 'data\lm'
    foreach ($name in $requiredLm) {
        $src = Join-Path $lmSrc $name
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing required model file: $src (run scripts\fetch-models.ps1 first)"
        }
        Copy-Item -LiteralPath $src -Destination (Join-Path $dstLm $name) -Force
    }

    $packsSrc = Join-Path $root 'data\packs'
    foreach ($pack in @('acg', 'quotes', 'it', 'meme', 'beauty', 'medical', 'legal', 'astro', 'acgmeme')) {
        foreach ($suffix in @('-add.tsv', '-boost.tsv', '-protect.tsv', '-sources.tsv', '.json')) {
            $name = "$pack$suffix"
            $src = Join-Path $packsSrc $name
            if (Test-Path -LiteralPath $src -PathType Leaf) {
                Copy-Item -LiteralPath $src -Destination (Join-Path $dstPacks $name) -Force
            }
        }
    }

    $openccSrc = Join-Path $root 'data\opencc'
    $openccFiles = @(
        'CJK_Compatibility_Ideographs.txt', 'TWVariantsRevPhrases.txt', 'TWVariantsRev.txt',
        'TSPhrases.txt', 'TSCharacters.txt', 'TWPhrasesRev.txt', 'STCharacters.txt'
    )
    foreach ($name in $openccFiles) {
        $src = Join-Path $openccSrc $name
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing required OpenCC table: $src"
        }
        Copy-Item -LiteralPath $src -Destination (Join-Path $dstOpencc $name) -Force
    }

    $evalExe = Join-Path $cargoTarget 'release\shanjie-eval.exe'
    $bigram = Join-Path $dstLm 'bigram.sjlm'
    $sjlxOut = Join-Path $dstLex 'lexicon-core.sjlx'
    Invoke-Checked $evalExe @('lexbin', 'build', '--lexicon', $lexSrc, '--out', $sjlxOut)
    if (Test-Path -LiteralPath (Join-Path $dstLex 'english.tsv') -PathType Leaf) {
        Invoke-Checked $evalExe @('engauto', 'build', '--lexicon', $dstLex, '--out', (Join-Path $dstLex 'english-auto.sjea'))
    }
    $predSrc = Join-Path $cargoTarget 'predidx-src-bench'
    if (Test-Path -LiteralPath $predSrc) { Remove-Item -LiteralPath $predSrc -Recurse -Force }
    Copy-Item -LiteralPath $lexSrc -Destination $predSrc -Recurse -Force
    Copy-Item -LiteralPath $sjlxOut -Destination $predSrc -Force
    try {
        Invoke-Checked $evalExe @('predidx', 'build', '--lexicon', $predSrc, '--lm', $bigram, '--out', (Join-Path $dstLex 'predidx-core.sjpi'))
        Copy-Item -LiteralPath (Join-Path $dstLex 'predidx-core.sjpi') -Destination $predSrc -Force
        Invoke-Checked $evalExe @('packimg', 'build', '--lexicon', $predSrc, '--packs', $dstPacks, '--lm', $bigram, '--out', (Join-Path $dstLex 'packs-default.sjpk'))
    } finally {
        if (Test-Path -LiteralPath $predSrc) { Remove-Item -LiteralPath $predSrc -Recurse -Force }
    }
} else {
    $distData = Join-Path $root 'dist\data'
    $requiredIndexes = @(
        'lexicon\lexicon-core.sjlx',
        'lexicon\english-auto.sjea',
        'lexicon\predidx-core.sjpi',
        'lexicon\packs-default.sjpk',
        'models.tsv'
    )
    foreach ($rel in $requiredIndexes) {
        $p = Join-Path $distData $rel
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
            throw "Missing precompiled index for -SkipBuild: $p (omit -SkipBuild or run scripts\build.ps1 first)"
        }
    }
    if ((Get-Sha256Lower (Join-Path $distData 'models.tsv')) -ne (Get-Sha256Lower $modelList)) {
        throw 'Stale dist model manifest; rebuild before using -SkipBuild.'
    }
    foreach ($dir in @('lexicon', 'packs', 'opencc')) {
        Copy-Item -LiteralPath (Join-Path $distData $dir) -Destination (Join-Path $dstData $dir) -Recurse -Force
    }
    $dstLm = Join-Path $dstData 'lm'
    New-Item -ItemType Directory -Path $dstLm | Out-Null
    foreach ($line in Get-Content -LiteralPath $modelList) {
        $name, $want, $description, $tag = $line -split '\t'
        $src = Join-Path $distData "lm\$name"
        if ((Get-Sha256Lower $src) -ne $want) { throw "Stale model: $src" }
        Copy-Item -LiteralPath $src -Destination $dstLm
    }
}

if ($External) {
    $sourceInfo = Get-Content -Raw -LiteralPath (Join-Path $dstDatasets 'sources.json') | ConvertFrom-Json
    $bundledDatasets = @($sourceInfo.datasets.PSObject.Properties.Name | ForEach-Object { "datasets/$_" })
    $defaultDatasets = @('datasets/project-key-full.txt', 'datasets/wm-pinyin-full.tsv')
    $variantsRel = $null
} else {
    $variantsSrc = Join-Path $root 'eval\bench\suite-v1\variants.tsv'
    if (-not (Test-Path -LiteralPath $variantsSrc -PathType Leaf)) {
        throw "Missing required benchmark variant table: $variantsSrc"
    }
    Copy-Item -LiteralPath $variantsSrc -Destination (Join-Path $dstDatasets 'variants.tsv') -Force
    $variantsRel = 'datasets/variants.tsv'

    $customDatasets = $Datasets.Count -gt 0
    if (-not $customDatasets) {
        $Datasets = @(
            'eval\bench\suite-v1\dev302.txt',
            'eval\bench\suite-v1\typing76.txt',
            'eval\bench\suite-v1\probe.txt',
            'eval\bench\suite-v2\fw.txt',
            'eval\bench\suite-v2\user-reported.txt'
        )
    }

    $bundledDatasets = @()
    $seenDatasetLeaves = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($ds in $Datasets) {
        $src = if ([IO.Path]::IsPathRooted($ds)) { $ds } else { Join-Path $root $ds }
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Dataset not found: $src"
        }
        $leaf = Split-Path -Leaf $src
        if (-not $seenDatasetLeaves.Add($leaf)) {
            throw "Duplicate dataset filename: $leaf"
        }
        Copy-Item -LiteralPath $src -Destination (Join-Path $dstDatasets $leaf) -Force
        $bundledDatasets += "datasets/$leaf"
    }
    [string[]]$defaultDatasets = if ($customDatasets) { [string[]]@($bundledDatasets) } else { [string[]]@('datasets/dev302.txt') }
}

foreach ($py in @('bench_compare.py', 'summarize-bench.py', 'analyze-trace.py')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $py) -Destination (Join-Path $dstScripts $py) -Force
}

Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination (Join-Path $outPath 'LICENSE') -Force
Get-ChildItem -LiteralPath (Join-Path $root 'LICENSES') -Force | Where-Object { $_.Name -ne 'upstream-rust' } | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $dstLicenses $_.Name) -Recurse -Force
}

if ($includeEngine) {
    $engineRunner = @'
#requires -Version 7.0
param(
    [ValidateSet('quick', 'full', 'isa', 'auto')]
    [string]$Suite = 'full',
    [string]$AssetMode = 'speed',
    [string]$Backends = '',
    [ValidateSet('default', 'AVX2', 'default,AVX2')]
    [string]$OneDnnMaxIsa,
    [string]$Threads = '',
    [string]$Affinity = '',
    [ValidateSet('chat', 'formal')]
    [string]$Profile = 'chat',
    [ValidateSet('off', 'on', 'model')]
    [string]$Pred = 'off',
    [string[]]$Datasets = @(),
    [string]$Variants = '',
    [switch]$NoVariants,
    [string]$Sentences = '',
    [ValidateSet('each', 'final')]
    [string]$Rerank = 'each',
    [switch]$SkipMicro,
    [switch]$SkipReplay,
    [switch]$MiniOnly,
    [string]$OutDir = ''
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

foreach ($mode in ($AssetMode -split ',' | Where-Object { $_ })) {
    if ($mode -notin @('speed', 'memory')) {
        throw "Invalid -AssetMode item '$mode' (expected speed, memory, or speed,memory)"
    }
}

$kitRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$manifestPath = Join-Path $kitRoot 'manifest.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "Missing manifest.json in $kitRoot"
}

Write-Host "[CHECK] Verifying kit integrity..."
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$compare = $manifest.compare_upstream -and -not $MiniOnly -and -not $SkipReplay
if (-not $Threads) { $Threads = if ($compare) { '1' } else { '1,2' } }
if ($compare -and ($Threads -ne '1' -or $Pred -ne 'off')) {
    throw 'Official comparison requires -Threads 1 and -Pred off. Use -MiniOnly for other settings.'
}
$manifestFiles = @($manifest.files)
foreach ($entry in $manifestFiles) {
    $full = Join-Path $kitRoot ($entry.path -replace '/', '\')
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "Missing kit file: $($entry.path)"
    }
    $got = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $entry.sha256) {
        throw "SHA-256 mismatch for $($entry.path): expected $($entry.sha256), got $got"
    }
}
Write-Host "[OK]    Verified $($manifestFiles.Count) files."

$exe = Join-Path $kitRoot 'shanjie-bench.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw "This kit does not include shanjie-bench.exe (repack with -Target all or -Target engine)."
}

function Find-Python {
    foreach ($spec in @(@('python'), @('py', '-3'))) {
        $cmd = Get-Command $spec[0] -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        $checkArgs = @()
        if ($spec.Count -gt 1) { $checkArgs += $spec[1..($spec.Count - 1)] }
        $checkArgs += @('-c', 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)')
        & $cmd.Source @checkArgs 2>$null
        if ($LASTEXITCODE -eq 0) {
            return ,(@($cmd.Source) + ($spec | Select-Object -Skip 1))
        }
    }
    return $null
}

function Resolve-DatasetPath([string]$Item) {
    $kitCandidate = Join-Path $kitRoot "datasets\$Item.txt"
    if (Test-Path -LiteralPath $kitCandidate -PathType Leaf) { return $kitCandidate }
    $kitCandidate = Join-Path $kitRoot "datasets\$Item.tsv"
    if (Test-Path -LiteralPath $kitCandidate -PathType Leaf) { return $kitCandidate }
    $relKit = Join-Path $kitRoot ($Item -replace '/', '\')
    if (Test-Path -LiteralPath $relKit -PathType Leaf) { return $relKit }
    $full = [IO.Path]::GetFullPath($Item, $PWD.Path)
    if (Test-Path -LiteralPath $full -PathType Leaf) { return $full }
    throw "Dataset not found: $Item"
}

$rawDatasets = @($Datasets | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$resolvedDatasets = @()
if ($rawDatasets.Count -eq 0) {
    $defaults = if ($manifest.external -and $Suite -ne 'full') {
        @($manifest.datasets | Where-Object { $_ -match '-quick\.(txt|tsv)$' })
    } elseif ($manifest.PSObject.Properties['default_datasets'] -and @($manifest.default_datasets).Count -gt 0) {
        @($manifest.default_datasets)
    } else {
        @($manifest.datasets | Select-Object -First 1)
    }
    foreach ($rel in $defaults) {
        $resolvedDatasets += (Join-Path $kitRoot ($rel -replace '/', '\'))
    }
} elseif ($rawDatasets.Count -eq 1 -and $rawDatasets[0] -eq 'all') {
    foreach ($rel in @($manifest.datasets)) {
        $resolvedDatasets += (Join-Path $kitRoot ($rel -replace '/', '\'))
    }
} else {
    foreach ($item in $rawDatasets) {
        $resolvedDatasets += (Resolve-DatasetPath $item)
    }
}

$variantsPath = ''
if (-not $NoVariants) {
    if ($Variants -ne '') {
        $variantsPath = [IO.Path]::GetFullPath($Variants, $PWD.Path)
        if (-not (Test-Path -LiteralPath $variantsPath -PathType Leaf)) {
            throw "Variants file not found: $variantsPath"
        }
    } elseif ($manifest.PSObject.Properties['variants'] -and $manifest.variants) {
        $variantsPath = Join-Path $kitRoot ($manifest.variants -replace '/', '\')
    }
}

$hostSlug = ((($env:COMPUTERNAME ?? 'host') -replace '[^A-Za-z0-9_-]', '-').Trim('-'))
if (-not $hostSlug) { $hostSlug = 'host' }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$targetOut = if ($OutDir) { [IO.Path]::GetFullPath($OutDir, $PWD.Path) } else { Join-Path $kitRoot "results\engine\${hostSlug}-${stamp}" }
if (Test-Path -LiteralPath $targetOut) { throw "Use a new output directory: $targetOut" }

Write-Host "[PROBE] Detecting CPU topology and supported ISA paths..."
& $exe probe --data $kitRoot --out (Join-Path $targetOut 'probe.json')
if ($LASTEXITCODE -ne 0) { throw "probe failed with exit code $LASTEXITCODE" }
$probe = Get-Content -LiteralPath (Join-Path $targetOut 'probe.json') -Raw | ConvertFrom-Json
if (-not $Backends) {
    $Backends = if ($manifest.onednn -eq 'none') { 'rust,int8' } else { 'onednn,rust,int8' }
}
if (-not $Sentences -and $manifest.external) {
    $Sentences = 'all'
} elseif (-not $Sentences -and $Suite -in @('full', 'auto')) {
    $sizes = foreach ($path in $resolvedDatasets) {
        (Get-Content -LiteralPath $path | Where-Object { $_.Trim() -and -not $_.StartsWith('#') } | Measure-Object).Count
    }
    $Sentences = [Math]::Min(100, [int]($sizes | Measure-Object -Minimum).Minimum)
    Write-Host "[PLAN]  $Sentences sentences per dataset"
}
if ($manifest.external -and -not $SkipReplay) {
    Write-Host "[PLAN]  External evaluation only, learning off. Sentences: $Sentences. Datasets: $($resolvedDatasets -join ', ')"
}
if (-not $OneDnnMaxIsa) {
    $OneDnnMaxIsa = if ($Suite -in @('isa', 'full') -and $manifest.onednn -eq 'AVX512' -and $probe.host.isa.avx512f) {
        'default,AVX2'
    } else { 'default' }
}
Write-Host "[PLAN]  Matrix: $Suite; oneDNN build: $($manifest.onednn); dispatcher limit: $OneDnnMaxIsa"

$argsList = @(
    'matrix',
    '--suite', $Suite.ToLowerInvariant(),
    '--onednn-max-isa', $OneDnnMaxIsa,
    '--data', $kitRoot,
    '--asset-mode', $AssetMode,
    '--backends', $Backends,
    '--threads', $Threads,
    '--profile', $Profile,
    '--pred', $Pred,
    '--rerank', $Rerank,
    '--out-dir', $targetOut
)
if ($Sentences) { $argsList += @('--sentences', $Sentences) }
if ($compare) {
    foreach ($rel in 'v1.3.2\upstream-bench.exe', 'v1.4.0\upstream-bench.exe', 'control-140\upstream-bench.exe') {
        $argsList += @('--upstream-exe', (Join-Path $kitRoot "upstream\$rel"))
    }
    $argsList += @('--upstream-modes', $AssetMode)
}
if ($Affinity) { $argsList += @('--affinity', $Affinity) }
if ($variantsPath) { $argsList += @('--variants', $variantsPath) }
if ($SkipMicro) { $argsList += '--skip-micro' }
if ($SkipReplay) { $argsList += '--skip-replay' }
foreach ($ds in $resolvedDatasets) {
    $argsList += @('--dataset', $ds)
}

Write-Host "[RUN]   Running benchmark matrix ($Suite, mode=$AssetMode, backends=$Backends, threads=$Threads)..."
& $exe @argsList
if ($LASTEXITCODE -ne 0) { throw "matrix failed with exit code $LASTEXITCODE" }

$py = Find-Python
$summarizer = Join-Path $kitRoot 'scripts\summarize-bench.py'
if ($py -and (Test-Path -LiteralPath $summarizer -PathType Leaf)) {
    $pyExe = $py[0]
    $pyArgs = @()
    if ($py.Count -gt 1) { $pyArgs += $py[1..($py.Count - 1)] }
    $pyArgs += @('-B', $summarizer, $targetOut, '--md', (Join-Path $targetOut 'summary.md'), '--csv', (Join-Path $targetOut 'summary.csv'))
    & $pyExe @pyArgs
    if ($LASTEXITCODE -ne 0) { throw "summarize-bench.py failed with exit code $LASTEXITCODE" }
}

Write-Host "[DONE]  Results saved under $targetOut"
'@
    Write-Utf8Lf (Join-Path $outPath 'run-bench.ps1') $engineRunner
}

if ($includeTyping) {
    $typingRunner = @'
#requires -Version 7.0
param(
    [string]$A = '',
    [string]$B = '',
    [string]$Dataset = '',
    [string]$Sentences = '',
    [int]$Rounds = 2,
    [string]$IntervalMs = '240,120',
    [long]$Seed = 1,
    [ValidateSet('chat', 'formal')]
    [string]$WritingMode = 'chat',
    [string]$Factor = '',
    [string]$OutDir = '',
    [switch]$CleanState
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$factors = @($Factor -split '[, ]+' | Where-Object { $_ })
foreach ($name in $factors) {
    if ($name -notin 'cpu', 'method', 'threads', 'asset_mode', 'affinity', 'build', 'engine') {
        throw "Unknown -Factor: $name"
    }
}
$intervals = @($IntervalMs -split '[, ]+' | Where-Object { $_ } | ForEach-Object { [int]$_ } | Select-Object -Unique)
if (-not $intervals) { throw 'Empty -IntervalMs' }

$kitRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$manifestPath = Join-Path $kitRoot 'manifest.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "Missing manifest.json in $kitRoot"
}

Write-Host "[CHECK] Verifying kit integrity..."
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$manifestFiles = @($manifest.files)
foreach ($entry in $manifestFiles) {
    $full = Join-Path $kitRoot ($entry.path -replace '/', '\')
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "Missing kit file: $($entry.path)"
    }
    $got = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $entry.sha256) {
        throw "SHA-256 mismatch for $($entry.path): expected $($entry.sha256), got $got"
    }
}
Write-Host "[OK]    Verified $($manifestFiles.Count) files."

$exe = Join-Path $kitRoot 'typing-bench.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw "This kit does not include typing-bench.exe (repack with -Target all or -Target typing)."
}

function Find-Python {
    foreach ($spec in @(@('python'), @('py', '-3'))) {
        $cmd = Get-Command $spec[0] -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        $checkArgs = @()
        if ($spec.Count -gt 1) { $checkArgs += $spec[1..($spec.Count - 1)] }
        $checkArgs += @('-c', 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)')
        & $cmd.Source @checkArgs 2>$null
        if ($LASTEXITCODE -eq 0) {
            return ,(@($cmd.Source) + ($spec | Select-Object -Skip 1))
        }
    }
    return $null
}

if (-not $Dataset) { $Dataset = if ($manifest.external) { 'project-key-typing' } else { 'dev302' } }
if (-not $Sentences) { $Sentences = if ($manifest.external) { 'all' } else { '24' } }
$dsCandidates = @(
    (Join-Path $kitRoot "datasets\$Dataset.txt"),
    (Join-Path $kitRoot "datasets\$Dataset.tsv"),
    (Join-Path $kitRoot ($Dataset -replace '/', '\')),
    ([IO.Path]::GetFullPath($Dataset, $PWD.Path))
)
$dsPath = $dsCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $dsPath) {
    throw "Dataset not found: $Dataset"
}

$hostSlug = ((($env:COMPUTERNAME ?? 'host') -replace '[^A-Za-z0-9_-]', '-').Trim('-'))
if (-not $hostSlug) { $hostSlug = 'host' }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$targetOut = if ($OutDir) { [IO.Path]::GetFullPath($OutDir, $PWD.Path) } else { Join-Path $kitRoot "results\typing\${hostSlug}-${stamp}" }
if (Test-Path -LiteralPath $targetOut) { throw "Use a new output directory: $targetOut" }
if ($manifest.compare_upstream -and -not $A -and -not $B) {
    if ($kitRoot -match '[,;]') { throw 'Move this kit to a path without commas or semicolons for typing comparisons.' }
    $backend = if ($manifest.onednn -eq 'none') { 'rust' } else { 'onednn' }
    $A = "kit=$kitRoot\upstream\v1.3.2,asset=speed"
    $B = "kit=$kitRoot\upstream\v1.4.0,asset=speed;backend=$backend,asset=speed,threads=1"
} elseif ($manifest.onednn -eq 'none' -and -not $A) {
    Write-Host '[PLAN]  No oneDNN in this kit. Using backend=rust for A.'
    $A = 'backend=rust'
}

$py = Find-Python
$analyzer = Join-Path $kitRoot 'scripts\analyze-trace.py'

try {
    foreach ($interval in $intervals) {
        $paceOut = Join-Path $targetOut "${interval}ms"
        $runArgs = @(
            'run', '--dataset', $dsPath, '--sentences', $Sentences, '--rounds', $Rounds,
            '--interval-ms', "$interval", '--seed', "$Seed", '--profile', $WritingMode, '--out', $paceOut
        )
        if ($manifest.external) { $runArgs += @('--learning', 'off') }
        if ($A) { $runArgs += @('--a', $A) }
        foreach ($spec in ($B -split '\s*;\s*' | Where-Object { $_ })) {
            $runArgs += @('--b', $spec)
        }
        Write-Host "[RUN]   typing-bench (${interval}ms)..."
        & $exe @runArgs
        if ($LASTEXITCODE -ne 0) { throw "typing-bench failed with exit code $LASTEXITCODE" }

        if ($py -and (Test-Path -LiteralPath $analyzer -PathType Leaf)) {
            $pyExe = $py[0]
            $pyArgs = @()
            if ($py.Count -gt 1) { $pyArgs += $py[1..($py.Count - 1)] }
            $pyArgs += @('-B', $analyzer, '--typing', $paceOut)
            foreach ($name in $factors) { $pyArgs += @('--factor', $name) }
            & $pyExe @pyArgs
            if ($LASTEXITCODE -ne 0) { throw "analyze-trace.py failed with exit code $LASTEXITCODE" }
        }
    }
} finally {
    if ($CleanState) {
        $benchReg = 'HKCU:\Software\BopoMolaMiniBench'
        $benchData = Join-Path $env:LOCALAPPDATA 'BopoMolaMiniBench'
        if (Test-Path -LiteralPath $benchReg) { Remove-Item -LiteralPath $benchReg -Recurse -Force }
        if ($env:LOCALAPPDATA -and (Test-Path -LiteralPath $benchData)) { Remove-Item -LiteralPath $benchData -Recurse -Force }
        Write-Host "[CLEAN] Removed temporary BopoMolaMiniBench registry and data directory."
    }
}

if (-not $py) {
    Write-Host "[INFO]  Python 3.10+ not found on this machine; generate summary.md/summary.csv later with:"
    Write-Host "        python scripts\analyze-trace.py --typing `"$targetOut`""
}
Write-Host "[DONE]  Results saved under $targetOut"
'@
    Write-Utf8Lf (Join-Path $outPath 'run-typing-bench.ps1') $typingRunner
}

$gitRev = ''
try {
    $gitRev = ((& git -C $root rev-parse --short HEAD 2>$null) | Select-Object -First 1)
    if (-not $gitRev) { $gitRev = 'unknown' }
} catch {
    $gitRev = 'unknown'
}

$checkFiles = [Collections.Generic.List[string]]::new()
if ($includeEngine) { $checkFiles.Add('run-bench.ps1') }
if ($includeTyping) { $checkFiles.Add('run-typing-bench.ps1') }
foreach ($bin in @('shanjie-bench.exe', 'bopomola-mini-host.exe', 'bopomola_mini_tip.dll', 'typing-bench.exe', 'dnnl.dll')) {
    if (Test-Path -LiteralPath (Join-Path $outPath $bin) -PathType Leaf) {
        $checkFiles.Add($bin)
    }
}
$directories = @('data', 'datasets', 'scripts')
if ($CompareUpstream) { $directories += 'upstream' }
foreach ($sub in $directories) {
    $subRoot = (Get-Item -LiteralPath (Join-Path $outPath $sub)).FullName
    Get-ChildItem -LiteralPath $subRoot -Recurse -File | Sort-Object FullName | ForEach-Object {
        $checkFiles.Add($sub + $_.FullName.Substring($subRoot.Length).Replace('\', '/'))
    }
}

$fileEntries = foreach ($rel in $checkFiles) {
    $full = Join-Path $outPath ($rel -replace '/', '\')
    [ordered]@{
        path   = $rel
        bytes  = (Get-Item -LiteralPath $full).Length
        sha256 = Get-Sha256Lower $full
    }
}

$manifestObj = [ordered]@{
    schema_version   = 2
    external         = [bool]$External
    compare_upstream = [bool]$CompareUpstream
    onednn           = if ($SkipOneDnn) { 'none' } elseif ($benchmarkDll) { 'AVX512' } else { 'product/local' }
    git_rev          = $gitRev
    created_utc      = (Get-Date).ToUniversalTime().ToString('o')
    targets          = [string[]]@($stagedTargets)
    default_datasets = [string[]]@($defaultDatasets)
    datasets         = [string[]]@($bundledDatasets)
    variants         = $variantsRel
    files            = [object[]]@($fileEntries)
}

$manifestJson = $manifestObj | ConvertTo-Json -Depth 5
Write-Utf8Lf (Join-Path $outPath 'manifest.json') $manifestJson

Write-Host "[OK]   Portable benchmark kit staged at $outPath (targets=$($stagedTargets -join ','), datasets=$($bundledDatasets.Count), files=$($checkFiles.Count))"

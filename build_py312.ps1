param(
    [string]$Version = "",
    [string]$PythonExe = "",
    [string]$OutputPath = "",
    [switch]$SkipArchive,
    [switch]$Archive,
    [switch]$FullRebuild
)

$ErrorActionPreference = "Stop"
if ($Archive -and $SkipArchive) {
    throw "Choose either -Archive or -SkipArchive."
}
$timer = [System.Diagnostics.Stopwatch]::StartNew()

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$releaseTools = Join-Path $scriptRoot "tools\package_release.ps1"
. $releaseTools

$PythonExe = Resolve-LCPython312 -RequestedPythonExe $PythonExe
$Version = Resolve-LCBuildVersion -ScriptRoot $scriptRoot -RequestedVersion $Version
$buildPaths = Resolve-LCBuildPaths -ScriptRoot $scriptRoot -Edition "full" -OutputPath $OutputPath
$distPath = $buildPaths.DistPath
$workPath = $buildPaths.WorkPath
$specPath = Join-Path $scriptRoot "LC_System.spec"
$cacheIndex = Join-Path $workPath "LC_System\release-cache.json"
$metadataPath = $buildPaths.MetadataPath
$metadata = New-LCBuildMetadata `
    -ScriptRoot $scriptRoot `
    -MetadataPath $metadataPath `
    -PythonExe $PythonExe `
    -Version $Version `
    -ProductName "LC System" `
    -ExeName "LC System.exe"
$seedAuditDb = Join-Path $metadataPath "audit.db"
$seedGenerator = Join-Path $scriptRoot "tools\generate_seed_audit_db.py"
$sdkRoot = Join-Path $scriptRoot "..\NKDIOLC_SDK"
$winRingSysCandidates = @(
    (Join-Path $sdkRoot "Sample\CPP\NK_IO_LC_TEST_Console\x64\Release\WinRing0x64.sys"),
    (Join-Path $sdkRoot "Sample\CPP\NK_IO_LC_TEST_Console\x64\Debug\WinRing0x64.sys"),
    (Join-Path $sdkRoot "Sample\Qt\NK_IO_LC_TEST_Qt\x64\Release\WinRing0x64.sys"),
    (Join-Path $sdkRoot "Sample\Qt\NK_IO_LC_TEST_Qt\x64\Debug\WinRing0x64.sys"),
    (Join-Path $sdkRoot "Sample\CPP\NK_IO_LC_TEST_Console\SDKLib\Lib\x64\WinRing0x64.sys"),
    (Join-Path $sdkRoot "Sample\Qt\NK_IO_LC_TEST_Qt\SDKLib\Lib\x64\WinRing0x64.sys"),
    (Join-Path $sdkRoot "Lib\x64\WinRing0x64.sys"),
    (Join-Path $sdkRoot "Bin\WinRing0x64.sys")
)
$winRingSys = $winRingSysCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1

if (-not $winRingSys -and (Test-Path -LiteralPath $sdkRoot)) {
    $winRingSys = Get-ChildItem -LiteralPath $sdkRoot -Recurse -Filter "WinRing0x64.sys" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notmatch "\\Lib\\x86\\" } |
        Select-Object -First 1 -ExpandProperty FullName
}

if (-not $winRingSys) {
    throw "WinRing0x64.sys was not found in the NKDIOLC_SDK paths required for packaging."
}

Write-Host "Using WinRing0x64.sys: $winRingSys"

Write-Host "Generating clean account database..."
& $PythonExe $seedGenerator $seedAuditDb
if ($LASTEXITCODE -ne 0) {
    throw "Failed to generate the clean account database."
}

Write-Host "Using Python 3.12 to build LC System V$Version..."
$previousVersionFile = $env:LC_SYSTEM_VERSION_FILE
$previousVersionInfo = $env:LC_SYSTEM_VERSION_INFO
$previousBuildManifest = $env:LC_SYSTEM_BUILD_MANIFEST
$env:LC_SYSTEM_VERSION_FILE = $metadata.VersionFile
$env:LC_SYSTEM_VERSION_INFO = $metadata.ResourceFile
$env:LC_SYSTEM_BUILD_MANIFEST = $metadata.ManifestFile
try {
    $reuse = (-not $FullRebuild) -and (Test-Path -LiteralPath $cacheIndex -PathType Leaf)
    if ($reuse) {
        & $PythonExe -m PyInstaller --noconfirm --distpath $distPath --workpath $workPath $specPath "--" "--reuse"
        # Only a rejected cache gets a second attempt. A genuine build error must be reported.
        if ($LASTEXITCODE -eq 42) {
            Write-Host "Cached inputs changed. Running a full build."
            $reuse = $false
        }
    }
    if (-not $reuse) {
        & $PythonExe -m PyInstaller --noconfirm --clean --distpath $distPath --workpath $workPath $specPath
    }
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed."
    }
}
finally {
    $env:LC_SYSTEM_VERSION_FILE = $previousVersionFile
    $env:LC_SYSTEM_VERSION_INFO = $previousVersionInfo
    $env:LC_SYSTEM_BUILD_MANIFEST = $previousBuildManifest
}

$exeDir = $buildPaths.BuildPath
if (-not (Test-Path -LiteralPath $exeDir)) {
    throw "Build output directory not found: $exeDir"
}
# Never distribute the build workstation's physical camera assignments. Leave an
# existing installation's device file untouched when a release is copied over it.
$stagedCameraSettings = Join-Path $exeDir "EmbeddingTest\config\camera_settings.json"
if (Test-Path -LiteralPath $stagedCameraSettings -PathType Leaf) {
    Remove-Item -LiteralPath $stagedCameraSettings -ErrorAction Stop
}
Copy-Item -LiteralPath $winRingSys -Destination (Join-Path $exeDir "WinRing0x64.sys") -Force
Write-Host "Copied WinRing0x64.sys to $exeDir"

$release = Publish-LCReleaseFolder `
    -DistPath $distPath `
    -BuildFolderName "LC System" `
    -ReleaseFolderName "LC System V$Version" `
    -ArchiveFileName "LC_System_V$Version.zip" `
    -ScriptRoot $scriptRoot -PythonExe $PythonExe -ExeName "LC System.exe" `
    -SkipArchive:(-not $Archive)

Write-Host "Built LC System V${Version}: $($release.ReleasePath)"
if ($release.ArchivePath) {
    Write-Host "Created release archive: $($release.ArchivePath)"
}
Write-Host ("Elapsed: {0:N1} seconds" -f $timer.Elapsed.TotalSeconds)

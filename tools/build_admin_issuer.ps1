# Build the separate issuer for the signing workstation only.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$cache = $env:PYINSTALLER_CONFIG_DIR
Push-Location -LiteralPath $root
try {
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $root 'artifacts/build/issuer-pyi-cache'
    $work = Join-Path $root 'artifacts/build/issuer'
    $dist = Join-Path $root 'artifacts/issuer'
    New-Item -ItemType Directory -Path $work,$dist -Force | Out-Null
    $name = 'LC ' + (-join ([char[]](0x4EBA,0x5458,0x6388,0x6743,0x5DE5,0x5177)))
    $options = @(
        '--noconfirm', '--onefile', '--windowed', '--name', $name,
        '--paths', $root, '--specpath', $work, '--workpath', $work, '--distpath', $dist
    )
    foreach ($module in 'numpy','pandas','matplotlib','torch','tensorflow','scipy','cv2','PIL','lxml','pytest','IPython','tkinter') {
        $options += '--exclude-module', $module
    }
    if (Test-Path -LiteralPath 'res/logo.ico') {
        $options += '--icon', (Join-Path $root 'res/logo.ico')
    }
    py -3.12 -B -m PyInstaller @options (Join-Path $root 'tools/admin_issuer.py')
    if ($LASTEXITCODE) { throw "Issuer build failed ($LASTEXITCODE)" }
    Write-Output (Join-Path $dist "$name.exe")
} finally {
    $env:PYINSTALLER_CONFIG_DIR = $cache
    Pop-Location
}

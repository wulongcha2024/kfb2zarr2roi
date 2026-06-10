param(
    [Parameter(Mandatory = $true)]
    [string]$InputDir,
    [Parameter(Mandatory = $true)]
    [string]$WorkRoot,
    [Parameter(Mandatory = $true)]
    [string]$LogPath
)

$ErrorActionPreference = "Stop"

$extractScript = Join-Path $PSScriptRoot "extract_kfb_tiles.ps1"
$buildScript = Join-Path $PSScriptRoot "build_svs_zarr.py"
$x86Pwsh = "C:\Windows\SysWOW64\WindowsPowerShell\v1.0\powershell.exe"

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    $line | Tee-Object -FilePath $LogPath -Append
}

function Test-IsSingleLevelZarr {
    param([string]$ZarrPath)
    if (-not (Test-Path -LiteralPath $ZarrPath)) {
        return $false
    }
    $extraLevels = Get-ChildItem -LiteralPath $ZarrPath -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.PSIsContainer -and $_.Name -match '^[1-9]\d*$' } |
        Select-Object -First 1
    return $null -eq $extraLevels
}

New-Item -ItemType Directory -Force -Path $WorkRoot | Out-Null
New-Item -ItemType File -Force -Path $LogPath | Out-Null

Get-ChildItem -LiteralPath $InputDir -Filter *.kfb | Sort-Object Name | ForEach-Object {
    $stem = [IO.Path]::GetFileNameWithoutExtension($_.Name)
    $zarrPath = Join-Path $InputDir ($stem + ".zarr")
    if (Test-IsSingleLevelZarr $zarrPath) {
        Write-Log "skip $stem (already exists)"
        return
    }

    $extractDir = Join-Path $WorkRoot $stem
    $baseTiff = Join-Path $WorkRoot ($stem + "_base.tif")

    Write-Log "start $stem"
    if (Test-Path -LiteralPath $extractDir) {
        Remove-Item -LiteralPath $extractDir -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $extractDir | Out-Null

    & $x86Pwsh -NoProfile -ExecutionPolicy Bypass -File $extractScript -KfbPath $_.FullName -OutputDir $extractDir
    Write-Log "extract done $stem"

    pixi run python -s $buildScript --extract-dir $extractDir --out-base-tiff $baseTiff --out-zarr $zarrPath
    Write-Log "build done $stem"

    if (Test-Path -LiteralPath $extractDir) {
        Remove-Item -LiteralPath $extractDir -Recurse -Force
    }
    if (Test-Path -LiteralPath $baseTiff) {
        Remove-Item -LiteralPath $baseTiff -Force
    }
    Write-Log "cleanup done $stem"
}

Write-Log "all done"

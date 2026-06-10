param(
    [Parameter(Mandatory = $true)]
    [string]$KfbPath,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string[]]$Scales
)

$ErrorActionPreference = "Stop"

if (-not $Scales -or $Scales.Count -eq 0) {
    $Scales = @("auto")
}

$dllPath = "C:\Program Files (x86)\kfbio\K-Viewer\KFBIO.DeepZoom.dll"
$asm = [Reflection.Assembly]::LoadFile($dllPath)
$dllType = $asm.GetType("DllImageFuc")

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$k = New-Object IMAGE_INFO_STRUCT
$ok = $dllType::InitImageFileFunc([ref]$k, $KfbPath)
if (-not $ok) {
    throw "InitImageFileFunc failed for $KfbPath"
}

$height = 0
$width = 0
$scanScale = 0
[single]$spendTime = 0
[double]$scanTime = 0
[single]$imageCapRes = 0
$tileSize = 0
$dllType::GetHeaderInfoFunc(
    $k,
    [ref]$height,
    [ref]$width,
    [ref]$scanScale,
    [ref]$spendTime,
    [ref]$scanTime,
    [ref]$imageCapRes,
    [ref]$tileSize
) | Out-Null

if ($Scales.Count -eq 1 -and $Scales[0] -eq "auto") {
    $Scales = @($scanScale.ToString([System.Globalization.CultureInfo]::InvariantCulture))
}

$metadata = [ordered]@{
    source_kfb = $KfbPath
    width = $width
    height = $height
    scan_scale = $scanScale
    image_cap_res_um_per_px = $imageCapRes
    tile_size = $tileSize
    extracted_scales = @()
}

foreach ($scaleText in $Scales) {
    [single]$scale = [single]::Parse($scaleText, [System.Globalization.CultureInfo]::InvariantCulture)
    $probeLen = 0
    $probePtr = [IntPtr]::Zero
    $probeOk = $dllType::GetImageStreamFunc([ref]$k, $scale, 0, 0, [ref]$probeLen, [ref]$probePtr)
    if ($probeLen -le 0) {
        Write-Host "skip scale=$scale (unsupported)"
        continue
    }
    if ($probePtr -ne [IntPtr]::Zero) {
        $dllType::DeleteImageDataFunc($probePtr) | Out-Null
    }

    $scaleTag = ($scale.ToString([System.Globalization.CultureInfo]::InvariantCulture)).Replace(".", "_")
    $scaleDir = Join-Path $OutputDir "scale_${scaleTag}"
    New-Item -ItemType Directory -Force -Path $scaleDir | Out-Null
    $scaleWidth = [int][Math]::Ceiling($width * $scale / $scanScale)
    $scaleHeight = [int][Math]::Ceiling($height * $scale / $scanScale)
    $cols = [int][Math]::Ceiling($scaleWidth / $tileSize)
    $rows = [int][Math]::Ceiling($scaleHeight / $tileSize)

    Write-Host "extract scale=$scale width=$scaleWidth height=$scaleHeight cols=$cols rows=$rows"

    for ($row = 0; $row -lt $rows; $row++) {
        $y = $row * $tileSize
        for ($col = 0; $col -lt $cols; $col++) {
            $x = $col * $tileSize
            $len = 0
            $ptr = [IntPtr]::Zero
            $okTile = $dllType::GetImageStreamFunc([ref]$k, $scale, $x, $y, [ref]$len, [ref]$ptr)
            if ($len -le 0 -or $ptr -eq [IntPtr]::Zero) {
                continue
            }

            $bytes = New-Object byte[] $len
            [Runtime.InteropServices.Marshal]::Copy($ptr, $bytes, 0, $len)
            [IO.File]::WriteAllBytes((Join-Path $scaleDir ("x{0}_y{1}.jpg" -f $x, $y)), $bytes)
            $dllType::DeleteImageDataFunc($ptr) | Out-Null
        }
        Write-Host "scale=$scale row=$($row + 1)/$rows"
    }

    $metadata.extracted_scales += [ordered]@{
        scale = $scale
        width = $scaleWidth
        height = $scaleHeight
        cols = $cols
        rows = $rows
    }
}

$metadataPath = Join-Path $OutputDir "metadata.json"
$metadata | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $metadataPath -Encoding UTF8

$dllType::UnInitImageFileFunc([ref]$k) | Out-Null

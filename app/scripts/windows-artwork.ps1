# Package the existing Synapse logo at the native sizes of the Start tiles and
# the wizard bitmaps required by the pinned Inno Setup compiler.
param([Parameter(Mandatory)][string]$Resources)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$logo = [Drawing.Image]::FromFile((Join-Path $PSScriptRoot '..\icons\icon.png'))
try {
    $assets = Get-ChildItem -LiteralPath $Resources -File | Where-Object {
        $_.Name -match '^(inno-(big|small)-\d+\.bmp|code_(70x70|150x150)\.png)$'
    }
    if ($assets.Count -ne 16) { throw 'Check the pinned Windows wizard and tile resource list' }
    foreach ($asset in $assets) {
        $original = [Drawing.Image]::FromFile($asset.FullName)
        try {
            $width = $original.Width
            $height = $original.Height
        } finally { $original.Dispose() }

        $tile = $asset.Extension -eq '.png'
        $format = if ($tile) { [Drawing.Imaging.PixelFormat]::Format32bppArgb } else { [Drawing.Imaging.PixelFormat]::Format24bppRgb }
        $output = [Drawing.Bitmap]::new($width, $height, $format)
        try {
            $graphics = [Drawing.Graphics]::FromImage($output)
            try {
                if (!$tile) { $graphics.Clear([Drawing.Color]::White) }
                $graphics.InterpolationMode = [Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
                $size = [Math]::Min($width, $height)
                $graphics.DrawImage($logo, [Drawing.Rectangle]::new(($width - $size) / 2, ($height - $size) / 2, $size, $size))
            } finally { $graphics.Dispose() }
            $encoding = if ($tile) { [Drawing.Imaging.ImageFormat]::Png } else { [Drawing.Imaging.ImageFormat]::Bmp }
            $output.Save($asset.FullName, $encoding)
        } finally { $output.Dispose() }
    }
} finally { $logo.Dispose() }

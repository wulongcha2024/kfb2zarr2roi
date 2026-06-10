# kfb2zarr2roi

Utilities for converting KFB whole-slide images into single-layer Zarr and exporting tiled ROI previews.

## What this repo contains

- `scripts/extract_kfb_tiles.ps1`
  - Reads KFB files through the local `kfbio` viewer DLL and extracts only the highest native resolution.
- `scripts/build_svs_zarr.py`
  - Rebuilds the extracted tiles into a single-layer Zarr dataset `0`.
- `scripts/run_batch_convert.ps1`
  - Batch conversion entrypoint for a folder of `.kfb` slides.
- `scripts/crop_zarr_to_npz.py`
  - Exports crop tiles from a Zarr slide to `.npz`.
- `scripts/ihc_analysis.py`
  - Saves ROI preview images with a `50 um` black scalebar and supports optional downstream IHC analysis.
- `scripts/run_full_roi_export.py`
  - Batch-tiles a Zarr slide into fixed-size ROIs with blank-tile filtering.
- `scripts/generate_grid_thumbnails.py`
  - Generates coordinate grid thumbnails for slide-level QC.
- `scripts/render_roi_overview_thumbnails.py`
  - Renders slide thumbnails with exported ROI boxes overlaid.

## Environment

This project uses `pixi`.

Key files:

- `pixi.toml`
- `pixi.lock`

Install the environment with:

```powershell
pixi install
```

## Typical workflow

1. Convert KFB to single-layer Zarr:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\run_batch_convert.ps1 `
  -InputDir .\20260610 `
  -WorkRoot .\kfb_work_20260610 `
  -LogPath .\kfb_work_20260610\batch_convert.log
```

2. Export tiled 2048x2048 ROIs with blank-tile filtering:

```powershell
pixi run python -s .\scripts\run_full_roi_export.py `
  --zarr-dir .\20260610 `
  --output-dir .\crop_outputs_2048_20260610 `
  --level 0 `
  --width 2048 `
  --height 2048 `
  --step-x 2048 `
  --step-y 2048 `
  --blank-threshold 0.92 `
  --min-tissue-fraction 0.08 `
  --scalebar-um 50 `
  --summary-json .\reports\roi_export_summary_2048_20260610.json
```

3. Generate slide-level thumbnails:

```powershell
pixi run python -s .\scripts\generate_grid_thumbnails.py `
  --input-dir .\20260610 `
  --output-dir .\thumbnails_grid_20260610 `
  --max-dim 5000

pixi run python -s .\scripts\render_roi_overview_thumbnails.py `
  --summary-json .\reports\roi_export_summary_2048_20260610.json `
  --output-dir .\thumbnails_roi_overview_20260610 `
  --max-dim 5000
```

## Notes

- The KFB reader path is based on `C:\Program Files (x86)\kfbio\K-Viewer`.
- The extraction call uses 32-bit PowerShell because the vendor DLL is 32-bit.
- Generated data and large slide outputs are intentionally ignored by git.

See `20260610_HANDOFF.md` for the current processing notes from this run.

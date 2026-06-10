from __future__ import annotations

import argparse
import json
from pathlib import Path

import zarr

from crop_zarr_to_npz import crop_one, resolve_crops
from ihc_analysis import analyze_npz


def run_one_zarr(
    source_zarr: Path,
    output_dir: Path,
    level: str,
    tiling_cfg: dict,
    filter_cfg: dict,
    analysis_cfg: dict,
    exclude_regions: list[dict],
) -> dict:
    group = zarr.open_group(str(source_zarr), mode="r")
    array = group[level]
    attrs = dict(group.attrs)
    sample_id = str(attrs.get("sample_id") or source_zarr.stem.replace(".zarr", ""))

    cfg = {
        "tiling": tiling_cfg,
        "exclude_regions": exclude_regions,
    }
    crops = resolve_crops(cfg, array.shape)

    results: list[dict] = []
    skipped_blank = 0
    for crop_cfg in crops:
        npz_path = crop_one(array, attrs, crop_cfg, output_dir, sample_id, source_zarr, filter_cfg)
        if npz_path is None:
            skipped_blank += 1
            continue
        results.append(analyze_npz(npz_path, analysis_cfg))

    return {
        "sample_id": sample_id,
        "source_zarr": str(source_zarr),
        "requested_count": len(crops),
        "exported_count": len(results),
        "skipped_blank_count": skipped_blank,
        "exclude_region_count": len(exclude_regions),
        "exclude_regions_applied": bool(exclude_regions),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--level", default="0")
    parser.add_argument("--width", type=int, default=2000)
    parser.add_argument("--height", type=int, default=1500)
    parser.add_argument("--step-x", type=int, default=2000)
    parser.add_argument("--step-y", type=int, default=1500)
    parser.add_argument("--offset-x", type=int, default=0)
    parser.add_argument("--offset-y", type=int, default=0)
    parser.add_argument("--blank-threshold", type=float, default=0.92)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.08)
    parser.add_argument("--scalebar-um", type=float, default=50.0)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()

    zarr_paths = sorted(args.zarr_dir.glob("*.zarr"))
    if not zarr_paths:
        raise FileNotFoundError(f"No .zarr directories found in {args.zarr_dir}")

    tiling_cfg = {
        "width": args.width,
        "height": args.height,
        "step_x": args.step_x,
        "step_y": args.step_y,
        "offset_x": args.offset_x,
        "offset_y": args.offset_y,
    }
    filter_cfg = {
        "skip_blank": True,
        "blank_threshold": args.blank_threshold,
        "min_tissue_fraction": args.min_tissue_fraction,
    }
    analysis_cfg = {
        "scalebar_um": args.scalebar_um,
        "overview_only": True,
    }
    exclude_regions: list[dict] = []

    all_results = []
    for zarr_path in zarr_paths:
        print(f"[RUN] {zarr_path.name}", flush=True)
        all_results.append(
            run_one_zarr(
                zarr_path,
                args.output_dir,
                args.level,
                tiling_cfg,
                filter_cfg,
                analysis_cfg,
                exclude_regions,
            )
        )

    summary = {
        "zarr_dir": str(args.zarr_dir),
        "output_dir": str(args.output_dir),
        "tiling": tiling_cfg,
        "filter": filter_cfg,
        "analysis": analysis_cfg,
        "exclude_regions": exclude_regions,
        "zarr_count": len(all_results),
        "items": all_results,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

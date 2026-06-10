from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import zarr


def load_config(path: Path) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def require_int(table: dict, key: str) -> int:
    value = table.get(key)
    if not isinstance(value, int):
        raise ValueError(f"Expected integer `{key}`, got {value!r}")
    return value


def _rectangles_overlap(a: dict, b: dict) -> bool:
    return not (
        a["x"] + a["width"] <= b["x"]
        or b["x"] + b["width"] <= a["x"]
        or a["y"] + a["height"] <= b["y"]
        or b["y"] + b["height"] <= a["y"]
    )


def _generate_tiled_crops(array_shape: tuple[int, ...], tiling_cfg: dict, exclude_regions: list[dict]) -> list[dict]:
    arr_h, arr_w = array_shape[:2]
    width = require_int(tiling_cfg, "width")
    height = require_int(tiling_cfg, "height")
    step_x = int(tiling_cfg.get("step_x", width))
    step_y = int(tiling_cfg.get("step_y", height))
    offset_x = int(tiling_cfg.get("offset_x", 0))
    offset_y = int(tiling_cfg.get("offset_y", 0))
    max_tiles = tiling_cfg.get("max_tiles")

    if step_x <= 0 or step_y <= 0:
        raise ValueError("`step_x` and `step_y` must be positive integers")

    crops: list[dict] = []
    tile_index = 0
    row_index = 0
    for y in range(offset_y, arr_h - height + 1, step_y):
        col_index = 0
        for x in range(offset_x, arr_w - width + 1, step_x):
            crop_cfg = {
                "name": f"tile_r{row_index:03d}_c{col_index:03d}",
                "x": x,
                "y": y,
                "width": width,
                "height": height,
            }
            if any(_rectangles_overlap(crop_cfg, region) for region in exclude_regions):
                col_index += 1
                continue
            crops.append(crop_cfg)
            tile_index += 1
            if isinstance(max_tiles, int) and tile_index >= max_tiles:
                return crops
            col_index += 1
        row_index += 1
    return crops


def resolve_crops(cfg: dict, array_shape: tuple[int, ...]) -> list[dict]:
    crops = cfg.get("crops", [])
    if crops:
        return crops

    tiling_cfg = cfg.get("tiling")
    if not tiling_cfg:
        raise ValueError("No `[[crops]]` entries or `[tiling]` section found in config")

    exclude_regions = cfg.get("exclude_regions", [])
    return _generate_tiled_crops(array_shape, tiling_cfg, exclude_regions)


def _estimate_tissue_fraction(data: np.ndarray, blank_threshold: float) -> float:
    rgb = np.asarray(data[..., :3], dtype=np.float32)
    if rgb.max() > 1:
        rgb = rgb / 255.0
    brightness = rgb.mean(axis=-1)
    tissue_mask = brightness < blank_threshold
    return float(tissue_mask.mean())


def crop_one(
    array,
    attrs: dict,
    crop_cfg: dict,
    output_root: Path,
    sample_id: str,
    source_zarr: Path,
    filter_cfg: dict | None = None,
) -> Path | None:
    name = crop_cfg.get("name")
    if not name:
        name = f"x{crop_cfg['x']}_y{crop_cfg['y']}_w{crop_cfg['width']}_h{crop_cfg['height']}"

    x = require_int(crop_cfg, "x")
    y = require_int(crop_cfg, "y")
    width = require_int(crop_cfg, "width")
    height = require_int(crop_cfg, "height")

    arr_h, arr_w, _ = array.shape
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(f"Invalid crop bounds for `{name}`")
    if x + width > arr_w or y + height > arr_h:
        raise ValueError(
            f"Crop `{name}` is out of bounds: array is {arr_w}x{arr_h}, requested x={x}, y={y}, width={width}, height={height}"
        )

    data = np.asarray(array[y : y + height, x : x + width, :])
    filter_cfg = filter_cfg or {}
    blank_threshold = float(filter_cfg.get("blank_threshold", 0.92))
    min_tissue_fraction = float(filter_cfg.get("min_tissue_fraction", 0.05))
    skip_blank = bool(filter_cfg.get("skip_blank", False))
    tissue_fraction = _estimate_tissue_fraction(data, blank_threshold)
    if skip_blank and tissue_fraction < min_tissue_fraction:
        return None

    pixel_size_um = float(attrs.get("pixel_size_um", attrs.get("image_cap_res_um_per_px", 1.0)))
    channel_names = attrs.get("channel_names", ["R", "G", "B"])

    crop_dir = output_root / sample_id / name
    crop_dir.mkdir(parents=True, exist_ok=True)
    npz_path = crop_dir / f"{name}.npz"

    np.savez_compressed(
        npz_path,
        data=data,
        channel_names=np.asarray(channel_names, dtype=object),
        sample_id=sample_id,
        crop_name=name,
        x=x,
        y=y,
        width=width,
        height=height,
        x_um=x * pixel_size_um,
        y_um=y * pixel_size_um,
        width_um=width * pixel_size_um,
        height_um=height * pixel_size_um,
        pixel_size_um=pixel_size_um,
        tissue_fraction=tissue_fraction,
        source_zarr=str(source_zarr),
        scan_scale=float(attrs.get("scan_scale", 0.0)),
    )
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    source_zarr = Path(cfg["source_zarr"])
    output_dir = Path(cfg.get("output_dir", "crop_outputs"))
    level = str(cfg.get("level", "0"))

    group = zarr.open_group(str(source_zarr), mode="r")
    array = group[level]
    attrs = dict(group.attrs)
    sample_id = str(cfg.get("sample_id") or attrs.get("sample_id") or source_zarr.stem.replace(".zarr", ""))
    crops = resolve_crops(cfg, array.shape)
    filter_cfg = cfg.get("filter", {})

    results = []
    skipped = 0
    for crop_cfg in crops:
        npz_path = crop_one(array, attrs, crop_cfg, output_dir, sample_id, source_zarr, filter_cfg)
        if npz_path is None:
            skipped += 1
            continue
        results.append(str(npz_path))

    print(
        json.dumps(
            {
                "sample_id": sample_id,
                "requested_count": len(crops),
                "count": len(results),
                "skipped": skipped,
                "outputs": results,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

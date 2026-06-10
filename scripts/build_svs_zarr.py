from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyvips
import tifffile
import zarr
from PIL import Image
from zarr.storage import LocalStore


def scale_tag(value: float) -> str:
    text = f"{value:g}"
    return text.replace(".", "_")


def tile_paths_for_scale(scale_dir: Path):
    for path in sorted(scale_dir.glob("x*_y*.jpg")):
        yield path


def build_base_tiff_and_zarr(extract_dir: Path, out_base_tiff: Path, out_zarr: Path) -> tuple[int, int, float, float]:
    meta = json.loads((extract_dir / "metadata.json").read_text(encoding="utf-8-sig"))
    base = meta["extracted_scales"][0]
    tile_size = int(meta["tile_size"])
    width = int(base["width"])
    height = int(base["height"])
    scan_scale = float(meta["scan_scale"])
    image_cap_res = float(meta["image_cap_res_um_per_px"])
    scale = float(base["scale"])
    sample_id = Path(meta["source_kfb"]).stem

    if out_base_tiff.exists():
        out_base_tiff.unlink()
    if out_zarr.exists():
        shutil.rmtree(out_zarr)

    base_mm = tifffile.memmap(out_base_tiff, shape=(height, width, 3), dtype=np.uint8, photometric="rgb", bigtiff=True)
    store = LocalStore(str(out_zarr))
    root = zarr.group(store=store, overwrite=True, zarr_format=3)
    level0 = root.create_array(
        "0",
        shape=(height, width, 3),
        chunks=(tile_size, tile_size, 3),
        dtype="uint8",
    )
    root.attrs.update(
        {
            "sample_id": sample_id,
            "source_kfb": meta["source_kfb"],
            "width": width,
            "height": height,
            "scan_scale": scan_scale,
            "image_cap_res_um_per_px": image_cap_res,
            "pixel_size_um": image_cap_res,
            "pixel_size_x_um": image_cap_res,
            "pixel_size_y_um": image_cap_res,
            "tile_size": tile_size,
            "channel_names": ["R", "G", "B"],
            "multiscales": [
                {
                    "name": "kfb_native",
                    "version": "0.4",
                    "datasets": [{"path": "0"}],
                    "axes": [
                        {"name": "y", "type": "space", "unit": "micrometer"},
                        {"name": "x", "type": "space", "unit": "micrometer"},
                        {"name": "c", "type": "channel"},
                    ],
                }
            ],
        }
    )

    scale_dir = extract_dir / f"scale_{scale_tag(scale)}"
    for tile_path in tile_paths_for_scale(scale_dir):
        stem = tile_path.stem
        x = int(stem.split("_")[0][1:])
        y = int(stem.split("_")[1][1:])
        tile = np.array(Image.open(tile_path).convert("RGB"), copy=False)
        tile_h = min(tile.shape[0], height - y)
        tile_w = min(tile.shape[1], width - x)
        tile = tile[:tile_h, :tile_w]
        base_mm[y : y + tile_h, x : x + tile_w] = tile
        level0[y : y + tile_h, x : x + tile_w] = tile

    base_mm.flush()
    return width, height, scan_scale, image_cap_res


def build_svs(base_tiff: Path, out_svs: Path, image_cap_res_um_per_px: float) -> None:
    if out_svs.exists():
        out_svs.unlink()
    image = pyvips.Image.new_from_file(str(base_tiff), access="sequential")
    pixels_per_cm = 10000.0 / image_cap_res_um_per_px
    xres = pixels_per_cm
    yres = pixels_per_cm
    image.tiffsave(
        str(out_svs),
        tile=True,
        tile_width=256,
        tile_height=256,
        pyramid=True,
        compression="lzw",
        bigtiff=True,
        subifd=True,
        xres=xres,
        yres=yres,
        resunit="cm",
    )


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-dir", type=Path, required=True)
    parser.add_argument("--out-base-tiff", type=Path, required=True)
    parser.add_argument("--out-svs", type=Path)
    parser.add_argument("--out-zarr", type=Path, required=True)
    args = parser.parse_args()

    width, height, scan_scale, image_cap_res = build_base_tiff_and_zarr(
        args.extract_dir, args.out_base_tiff, args.out_zarr
    )
    if args.out_svs is not None:
        build_svs(args.out_base_tiff, args.out_svs, image_cap_res)
    print(
        json.dumps(
            {
                "width": width,
                "height": height,
                "scan_scale": scan_scale,
                "image_cap_res_um_per_px": image_cap_res,
                "svs": str(args.out_svs) if args.out_svs is not None else None,
                "zarr": str(args.out_zarr),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    os._exit(0)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import zarr


def pick_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def nice_step(max_dim: int) -> int:
    if max_dim <= 15000:
        return 2000
    if max_dim <= 30000:
        return 3000
    if max_dim <= 60000:
        return 5000
    return 10000


def render_thumbnail(zarr_path: Path, output_path: Path, max_dim: int) -> dict:
    group = zarr.open_group(str(zarr_path), mode="r")
    array = group["0"]
    h, w, c = array.shape
    step = max(1, math.ceil(max(h, w) / max_dim))
    thumb = np.asarray(array[::step, ::step, :])
    image = Image.fromarray(thumb, mode="RGB")
    draw = ImageDraw.Draw(image)

    grid_px = nice_step(max(h, w))
    font = pick_font(max(16, image.width // 90))
    small_font = pick_font(max(14, image.width // 115))

    for x in range(0, w, grid_px):
        tx = min(image.width - 1, x // step)
        draw.line([(tx, 0), (tx, image.height - 1)], fill=(255, 255, 255), width=max(1, image.width // 1200))
        if x < w:
            label = f"x={x}"
            bbox = draw.textbbox((0, 0), label, font=font)
            pad = 6
            box = (tx + 6, 6, tx + 6 + (bbox[2] - bbox[0]) + pad * 2, 6 + (bbox[3] - bbox[1]) + pad * 2)
            if box[2] < image.width:
                draw.rounded_rectangle(box, radius=6, fill=(0, 0, 0, 140))
                draw.text((box[0] + pad, box[1] + pad), label, fill=(255, 255, 255), font=font)

    for y in range(0, h, grid_px):
        ty = min(image.height - 1, y // step)
        draw.line([(0, ty), (image.width - 1, ty)], fill=(255, 255, 255), width=max(1, image.width // 1200))
        if y < h:
            label = f"y={y}"
            bbox = draw.textbbox((0, 0), label, font=font)
            pad = 6
            box = (6, ty + 6, 6 + (bbox[2] - bbox[0]) + pad * 2, ty + 6 + (bbox[3] - bbox[1]) + pad * 2)
            if box[3] < image.height:
                draw.rounded_rectangle(box, radius=6, fill=(0, 0, 0, 140))
                draw.text((box[0] + pad, box[1] + pad), label, fill=(255, 255, 255), font=font)

    title = f"{zarr_path.stem}  |  {w}x{h}  |  step={step}"
    title_bbox = draw.textbbox((0, 0), title, font=small_font)
    pad = 8
    title_box = (
        12,
        image.height - (title_bbox[3] - title_bbox[1]) - pad * 2 - 12,
        12 + (title_bbox[2] - title_bbox[0]) + pad * 2,
        image.height - 12,
    )
    draw.rounded_rectangle(title_box, radius=8, fill=(0, 0, 0, 160))
    draw.text((title_box[0] + pad, title_box[1] + pad), title, fill=(255, 255, 255), font=small_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", compress_level=2)
    return {
        "sample": zarr_path.stem,
        "shape": [h, w, c],
        "thumbnail_shape": [image.height, image.width, 3],
        "grid_px": grid_px,
        "step": step,
        "output": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-dim", type=int, default=5000)
    args = parser.parse_args()

    results = []
    for zarr_path in sorted(args.input_dir.glob("*.zarr")):
        out_path = args.output_dir / f"{zarr_path.stem}_grid.png"
        results.append(render_thumbnail(zarr_path, out_path, args.max_dim))

    manifest = args.output_dir / "manifest.json"
    manifest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(results), "manifest": str(manifest)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

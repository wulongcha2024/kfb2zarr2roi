from __future__ import annotations

import argparse
import json
import math
import re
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


def load_summary(summary_path: Path) -> dict:
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _infer_box_from_name(name: str, tiling: dict) -> dict | None:
    match = re.fullmatch(r"tile_r(\d+)_c(\d+)", name)
    if not match:
        return None
    row = int(match.group(1))
    col = int(match.group(2))
    width = int(tiling["width"])
    height = int(tiling["height"])
    step_x = int(tiling["step_x"])
    step_y = int(tiling["step_y"])
    offset_x = int(tiling.get("offset_x", 0))
    offset_y = int(tiling.get("offset_y", 0))
    return {
        "name": name,
        "x": offset_x + col * step_x,
        "y": offset_y + row * step_y,
        "width": width,
        "height": height,
    }


def load_roi_boxes(item: dict, tiling: dict) -> list[dict]:
    boxes: list[dict] = []
    for result in item.get("results", []):
        npz_path = Path(result["npz_path"])
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=True) as npz:
                boxes.append(
                    {
                        "name": str(npz["crop_name"].tolist()),
                        "x": int(npz["x"]),
                        "y": int(npz["y"]),
                        "width": int(npz["width"]),
                        "height": int(npz["height"]),
                    }
                )
            continue

        inferred = _infer_box_from_name(npz_path.stem, tiling)
        if inferred is not None:
            boxes.append(inferred)
    return boxes


def format_roi_label(name: str) -> str:
    match = re.fullmatch(r"tile_r(\d+)_c(\d+)", name)
    if match:
        return f"r{match.group(1)}\nc{match.group(2)}"
    match = re.fullmatch(r"tile_r(\d+)", name)
    if match:
        return f"r{match.group(1)}"
    return name


def render_thumbnail(zarr_path: Path, output_path: Path, roi_boxes: list[dict], max_dim: int) -> dict:
    group = zarr.open_group(str(zarr_path), mode="r")
    array = group["0"]
    h, w, _ = array.shape
    step = max(1, math.ceil(max(h, w) / max_dim))
    thumb = np.asarray(array[::step, ::step, :])
    image = Image.fromarray(thumb, mode="RGB")
    draw = ImageDraw.Draw(image)

    font = pick_font(max(10, image.width // 120))
    small_font = pick_font(max(14, image.width // 100))
    outline_width = max(1, image.width // 900)

    for roi in roi_boxes:
        x1 = min(image.width - 1, roi["x"] // step)
        y1 = min(image.height - 1, roi["y"] // step)
        x2 = min(image.width - 1, (roi["x"] + roi["width"]) // step)
        y2 = min(image.height - 1, (roi["y"] + roi["height"]) // step)
        draw.rectangle((x1, y1, x2, y2), outline=(0, 0, 0), width=outline_width)

        label = format_roi_label(roi["name"])
        pad = max(2, image.width // 500)
        bbox = draw.multiline_textbbox((0, 0), label, font=font, spacing=1)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        tx = min(max(0, x1 + pad), max(0, image.width - text_w - pad * 2))
        ty = min(max(0, y1 + pad), max(0, image.height - text_h - pad * 2))
        draw.rectangle((tx, ty, tx + text_w + pad * 2, ty + text_h + pad * 2), fill=(255, 255, 255))
        draw.multiline_text((tx + pad, ty + pad), label, fill=(0, 0, 0), font=font, spacing=1)

    title = f"{zarr_path.stem} | ROI={len(roi_boxes)}"
    pad = 8
    title_bbox = draw.textbbox((0, 0), title, font=small_font)
    title_box = (
        12,
        image.height - (title_bbox[3] - title_bbox[1]) - pad * 2 - 12,
        12 + (title_bbox[2] - title_bbox[0]) + pad * 2,
        image.height - 12,
    )
    draw.rectangle(title_box, fill=(255, 255, 255))
    draw.text((title_box[0] + pad, title_box[1] + pad), title, fill=(0, 0, 0), font=small_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", compress_level=2)
    return {
        "sample_id": zarr_path.stem,
        "roi_count": len(roi_boxes),
        "output": str(output_path),
        "thumbnail_shape": [image.height, image.width, 3],
        "step": step,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-dim", type=int, default=5000)
    args = parser.parse_args()

    summary = load_summary(args.summary_json)
    tiling = summary["tiling"]
    results = []
    for item in summary["items"]:
        zarr_path = Path(item["source_zarr"])
        roi_boxes = load_roi_boxes(item, tiling)
        output_path = args.output_dir / f"{item['sample_id']}_roi_overview.png"
        results.append(render_thumbnail(zarr_path, output_path, roi_boxes, args.max_dim))

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(results), "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

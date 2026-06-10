from __future__ import annotations

import argparse
import json
import os
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

# Jupyter kernels may export an interactive backend that breaks headless pixi runs.
os.environ.pop("MPLBACKEND", None)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np


@dataclass
class AnalysisConfig:
    pixel_um: float | None = None
    scalebar_um: float = 50.0
    overview_only: bool = False
    nuc_smooth_sigma: float = 1.0
    nuc_min_size: int = 25
    nuc_hole_size: int = 30
    nuc_min_distance: int = 6
    cell_expand_radius: int = 10
    tissue_min_size: int = 300
    tissue_hole_size: int = 300
    hematoxylin_gamma: float = 0.85
    dab_gamma: float = 0.75
    h_score_thresholds: tuple[float, float, float] = (0.1, 0.3, 0.6)
    image_name: str | None = None
    panel_name: str | None = None
    csv_name: str = "cell_dab_quantification.csv"
    report_name: str = "h_score_report.txt"
    summary_name: str = "analysis_summary.json"
    output_dir_name: str = "ihc_analysis_outputs"


def _normalize_01(x: np.ndarray, pmin: float = 1, pmax: float = 99.8, gamma: float = 1.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = np.percentile(x, [pmin, pmax])
    y = (x - lo) / (hi - lo + 1e-8)
    y = np.clip(y, 0, 1)
    if gamma != 1:
        y = y**gamma
    return y.astype(np.float32)


def load_npz_rgb(npz_path: Path) -> tuple[np.ndarray, dict]:
    # Crop outputs include object-typed metadata such as channel_names.
    with np.load(npz_path, allow_pickle=True) as npz:
        meta = {key: npz[key].tolist() if npz[key].ndim == 0 else npz[key] for key in npz.files if key != "data"}
        img = npz["data"] if "data" in npz else npz[npz.files[0]]

    if img.ndim == 3 and img.shape[0] in (1, 3, 4):
        img = np.transpose(img, (1, 2, 0))

    if img.ndim == 3 and img.shape[-1] not in (1, 3, 4):
        img = np.squeeze(img)

    img = np.asarray(img)
    if img.max() > 1:
        img = img / 255.0
    img = np.clip(img, 0, 1).astype(np.float32)

    if img.ndim == 2:
        rgb = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 1:
        rgb = np.repeat(img, 3, axis=-1)
    else:
        rgb = img[..., :3]

    return rgb, meta


def add_scalebar(ax: plt.Axes, img_shape: tuple[int, ...], pixel_um: float, length_um: float) -> None:
    height, width = img_shape[:2]
    length_px = length_um / pixel_um
    margin_x = width * 0.04
    margin_y = height * 0.045
    x2 = width - margin_x
    x1 = x2 - length_px
    y = height - margin_y
    text_y = y - max(height * 0.018, 18)

    ax.plot(
        [x1, x2],
        [y, y],
        color="black",
        lw=3,
        solid_capstyle="butt",
        path_effects=[pe.Stroke(linewidth=4.5, foreground="white"), pe.Normal()],
    )
    label = ax.text(
        (x1 + x2) / 2,
        text_y,
        f"{int(length_um)} um",
        color="black",
        fontsize=9,
        ha="center",
        va="bottom",
    )
    label.set_path_effects([pe.Stroke(linewidth=2.5, foreground="white"), pe.Normal()])


def deconvolve_ihc_rgb(rgb: np.ndarray, cfg: AnalysisConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from skimage import color

    rgb_safe = np.clip(rgb, 1e-6, 1.0)
    hed = color.rgb2hed(rgb_safe)

    hematoxylin_raw = np.clip(hed[..., 0], 0, None)
    dab_raw = np.clip(hed[..., 2], 0, None)

    hematoxylin = _normalize_01(hematoxylin_raw, pmin=1, pmax=99.7, gamma=cfg.hematoxylin_gamma)
    dab = _normalize_01(dab_raw, pmin=1, pmax=99.8, gamma=cfg.dab_gamma)
    return hematoxylin_raw, dab_raw, hematoxylin, dab


def segment_nuclei_from_hematoxylin(hematoxylin: np.ndarray, cfg: AnalysisConfig) -> tuple[np.ndarray, np.ndarray]:
    from scipy import ndimage as ndi
    from skimage import feature, filters, measure, morphology, segmentation

    h_smooth = filters.gaussian(hematoxylin, sigma=cfg.nuc_smooth_sigma)
    thr = filters.threshold_otsu(h_smooth)
    nuc_mask = h_smooth > thr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        nuc_mask = morphology.remove_small_objects(nuc_mask, min_size=cfg.nuc_min_size)
        nuc_mask = morphology.remove_small_holes(nuc_mask, area_threshold=cfg.nuc_hole_size)

    distance = ndi.distance_transform_edt(nuc_mask)
    coords = feature.peak_local_max(distance, min_distance=cfg.nuc_min_distance, labels=nuc_mask)

    markers = np.zeros_like(hematoxylin, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i

    markers = measure.label(markers > 0)
    nuclei_labels = segmentation.watershed(-distance, markers, mask=nuc_mask)
    return nuc_mask, nuclei_labels


def make_pseudo_cells(nuclei_labels: np.ndarray, hematoxylin: np.ndarray, dab: np.ndarray, cfg: AnalysisConfig) -> tuple[np.ndarray, np.ndarray]:
    from scipy import ndimage as ndi
    from skimage import filters, morphology, segmentation

    tissue_score = 0.65 * filters.gaussian(hematoxylin, sigma=2) + 0.35 * filters.gaussian(dab, sigma=2)
    thr = filters.threshold_otsu(tissue_score)
    tissue_mask = tissue_score > thr * 0.65

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        tissue_mask = morphology.remove_small_objects(tissue_mask, min_size=cfg.tissue_min_size)
        tissue_mask = morphology.remove_small_holes(tissue_mask, area_threshold=cfg.tissue_hole_size)

    nuc_binary = nuclei_labels > 0
    dist_to_nuc = ndi.distance_transform_edt(~nuc_binary)
    cell_domain = tissue_mask & (dist_to_nuc <= cfg.cell_expand_radius)
    pseudo_cells = segmentation.watershed(dist_to_nuc, nuclei_labels, mask=cell_domain)
    return tissue_mask, pseudo_cells


def calculate_h_score(df: pd.DataFrame, dab_column: str, thresholds: tuple[float, float, float]) -> tuple[float, dict[str, int]]:
    dab_values = df[dab_column].to_numpy()
    total_cells = len(dab_values)
    if total_cells == 0:
        return 0.0, {"0": 0, "1+": 0, "2+": 0, "3+": 0}

    t0, t1, t2 = thresholds
    counts = [0, 0, 0, 0]
    for value in dab_values:
        if value <= t0:
            counts[0] += 1
        elif value <= t1:
            counts[1] += 1
        elif value <= t2:
            counts[2] += 1
        else:
            counts[3] += 1

    pct_1 = counts[1] / total_cells * 100
    pct_2 = counts[2] / total_cells * 100
    pct_3 = counts[3] / total_cells * 100
    h_score = pct_1 + 2 * pct_2 + 3 * pct_3
    return h_score, {"0": counts[0], "1+": counts[1], "2+": counts[2], "3+": counts[3]}


def quantify_cells(
    pseudo_cells: np.ndarray,
    nuclei_labels: np.ndarray,
    hematoxylin: np.ndarray,
    dab_raw: np.ndarray,
    dab_display: np.ndarray,
    cfg: AnalysisConfig,
) -> tuple[pd.DataFrame, float, dict[str, int]]:
    import pandas as pd
    from skimage import measure

    props = measure.regionprops_table(
        pseudo_cells,
        intensity_image=dab_raw,
        properties=["label", "area", "centroid", "mean_intensity", "max_intensity"],
    )
    df = pd.DataFrame(props).rename(
        columns={
            "label": "cell_id",
            "area": "area_px",
            "centroid-0": "y",
            "centroid-1": "x",
            "mean_intensity": "dab_raw_mean",
            "max_intensity": "dab_raw_max",
        }
    )

    dab_display_mean: list[float] = []
    hematoxylin_mean: list[float] = []
    nuclear_area: list[int] = []
    for cell_id in df["cell_id"].to_numpy():
        cell_mask = pseudo_cells == cell_id
        nuc_mask = nuclei_labels == cell_id
        dab_display_mean.append(float(dab_display[cell_mask].mean()))
        hematoxylin_mean.append(float(hematoxylin[cell_mask].mean()))
        nuclear_area.append(int(nuc_mask.sum()))

    df["dab_display_mean"] = dab_display_mean
    df["hematoxylin_mean"] = hematoxylin_mean
    df["nuclear_area_px"] = nuclear_area

    h_score, intensity_dist = calculate_h_score(df, "dab_display_mean", cfg.h_score_thresholds)
    return df, h_score, intensity_dist


def save_overview_image(rgb: np.ndarray, output_path: Path, pixel_um: float, scalebar_um: float) -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(rgb)
    ax.axis("off")
    add_scalebar(ax, rgb.shape, pixel_um, scalebar_um)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_analysis_panel(
    rgb: np.ndarray,
    hematoxylin: np.ndarray,
    dab: np.ndarray,
    nuclei_labels: np.ndarray,
    pseudo_cells: np.ndarray,
    output_path: Path,
) -> None:
    from skimage import color

    fig, axes = plt.subplots(2, 3, figsize=(14, 10))
    ax = axes.ravel()
    ax[0].imshow(rgb)
    ax[0].set_title("RGB")
    ax[1].imshow(hematoxylin, cmap="Blues")
    ax[1].set_title("Hematoxylin")
    ax[2].imshow(dab, cmap="Oranges")
    ax[2].set_title("DAB")
    ax[3].imshow(nuclei_labels > 0, cmap="gray")
    ax[3].set_title("Nuclei mask")
    ax[4].imshow(color.label2rgb(nuclei_labels, bg_label=0, bg_color=(0, 0, 0)))
    ax[4].set_title("Nuclei labels")
    ax[5].imshow(color.label2rgb(pseudo_cells, bg_label=0, bg_color=(0, 0, 0)))
    ax[5].set_title("Pseudo-cells")
    for item in ax:
        item.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _coerce_analysis_config(raw: dict | None) -> AnalysisConfig:
    raw = raw or {}
    if "h_score_thresholds" in raw:
        raw["h_score_thresholds"] = tuple(raw["h_score_thresholds"])
    return AnalysisConfig(**raw)


def analyze_npz(npz_path: Path, raw_config: dict | None = None) -> dict:
    cfg = _coerce_analysis_config(raw_config)
    rgb, meta = load_npz_rgb(npz_path)

    pixel_um = float(cfg.pixel_um or meta.get("pixel_size_um", 1.0))
    output_dir = npz_path.parent / cfg.output_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)

    image_name = cfg.image_name or f"{npz_path.stem}.png"
    panel_name = cfg.panel_name or f"{npz_path.stem}_analysis_panel.png"
    image_path = output_dir / image_name
    panel_path = output_dir / panel_name
    csv_path = output_dir / cfg.csv_name
    report_path = output_dir / cfg.report_name
    summary_path = output_dir / cfg.summary_name

    save_overview_image(rgb, image_path, pixel_um, cfg.scalebar_um)

    if cfg.overview_only:
        summary = {
            "npz_path": str(npz_path),
            "output_dir": str(output_dir),
            "image_path": str(image_path),
            "analysis_panel_path": None,
            "csv_path": None,
            "report_path": None,
            "summary_path": str(summary_path),
            "cell_count": None,
            "h_score": None,
            "intensity_distribution": None,
            "pixel_um": pixel_um,
            "config": asdict(cfg),
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    hematoxylin_raw, dab_raw, hematoxylin, dab = deconvolve_ihc_rgb(rgb, cfg)
    _, nuclei_labels = segment_nuclei_from_hematoxylin(hematoxylin, cfg)
    _, pseudo_cells = make_pseudo_cells(nuclei_labels, hematoxylin, dab, cfg)
    df, h_score, intensity_dist = quantify_cells(pseudo_cells, nuclei_labels, hematoxylin, dab_raw, dab, cfg)
    save_analysis_panel(rgb, hematoxylin, dab, nuclei_labels, pseudo_cells, panel_path)

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    report_lines = [
        "=" * 50,
        "H-SCORE REPORT",
        "=" * 50,
        f"Image: {npz_path.name}",
        f"Total cells analyzed: {len(df)}",
        "",
        "Cell distribution:",
        f"  0  (Negative):    {intensity_dist['0']:4d} cells",
        f"  1+ (Weak):        {intensity_dist['1+']:4d} cells",
        f"  2+ (Moderate):    {intensity_dist['2+']:4d} cells",
        f"  3+ (Strong):      {intensity_dist['3+']:4d} cells",
        "",
        f"H-SCORE = {h_score:.1f}",
        "=" * 50,
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    summary = {
        "npz_path": str(npz_path),
        "output_dir": str(output_dir),
        "image_path": str(image_path),
        "analysis_panel_path": str(panel_path),
        "csv_path": str(csv_path),
        "report_path": str(report_path),
        "summary_path": str(summary_path),
        "cell_count": int(len(df)),
        "h_score": float(h_score),
        "intensity_distribution": intensity_dist,
        "pixel_um": pixel_um,
        "config": asdict(cfg),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--pixel-um", type=float)
    parser.add_argument("--scalebar-um", type=float, default=50.0)
    parser.add_argument("--overview-only", action="store_true")
    parser.add_argument("--nuc-smooth-sigma", type=float, default=1.0)
    parser.add_argument("--nuc-min-size", type=int, default=25)
    parser.add_argument("--nuc-hole-size", type=int, default=30)
    parser.add_argument("--nuc-min-distance", type=int, default=6)
    parser.add_argument("--cell-expand-radius", type=int, default=10)
    parser.add_argument("--tissue-min-size", type=int, default=300)
    parser.add_argument("--tissue-hole-size", type=int, default=300)
    parser.add_argument("--hematoxylin-gamma", type=float, default=0.85)
    parser.add_argument("--dab-gamma", type=float, default=0.75)
    parser.add_argument("--h-score-thresholds", type=float, nargs=3, metavar=("T0", "T1", "T2"), default=(0.1, 0.3, 0.6))
    args = parser.parse_args()

    summary = analyze_npz(
        args.npz,
        {
            "pixel_um": args.pixel_um,
            "scalebar_um": args.scalebar_um,
            "overview_only": args.overview_only,
            "nuc_smooth_sigma": args.nuc_smooth_sigma,
            "nuc_min_size": args.nuc_min_size,
            "nuc_hole_size": args.nuc_hole_size,
            "nuc_min_distance": args.nuc_min_distance,
            "cell_expand_radius": args.cell_expand_radius,
            "tissue_min_size": args.tissue_min_size,
            "tissue_hole_size": args.tissue_hole_size,
            "hematoxylin_gamma": args.hematoxylin_gamma,
            "dab_gamma": args.dab_gamma,
            "h_score_thresholds": tuple(args.h_score_thresholds),
        },
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

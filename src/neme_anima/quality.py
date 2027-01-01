"""Per-frame quality metrics: sharpness, visibility, mask connectedness.

These run cheap and are used by frame_select.py to rank frames within a tracklet.
Mask-based metrics are optional — they're only useful once a segmentation mask
is available (i.e., after the crop step). The frame ranker can run with bbox-
based metrics alone and use mask metrics only when re-ranking finalists.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from neme_anima.config import QualityConfig


def sharpness(crop_rgb: np.ndarray) -> float:
    """Laplacian variance: higher = sharper. Robust to brightness, sensitive to blur."""
    if crop_rgb.size == 0 or min(crop_rgb.shape[:2]) < 3:
        return 0.0
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def bbox_visibility(
    bbox: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    edge_margin: int = 2,
) -> float:
    """Fraction of bbox NOT touching the frame edge.

    Returns 1.0 when the bbox sits comfortably inside the frame, less when any
    side abuts the border (indicating the character is being chopped at the edge).
    """
    x1, y1, x2, y2 = bbox
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    if bw == 0 or bh == 0:
        return 0.0
    chopped = 0
    if x1 <= edge_margin:
        chopped += 1
    if y1 <= edge_margin:
        chopped += 1
    if x2 >= frame_w - edge_margin:
        chopped += 1
    if y2 >= frame_h - edge_margin:
        chopped += 1
    # Each chopped side reduces visibility by 0.25.
    return max(0.0, 1.0 - 0.25 * chopped)


def aspect_ratio_score(bbox: tuple[int, int, int, int]) -> float:
    """Penalize extreme aspect ratios (e.g., a sliver-thin or pancake-flat bbox).

    Anime full-body shots are typically taller than wide (~0.4-0.6 width/height).
    Score is 1 at ratio 0.5, falling toward 0 as ratio diverges.
    """
    x1, y1, x2, y2 = bbox
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    ratio = w / h
    # Quadratic falloff centered at 0.5; broadly tolerant from 0.2 to 1.5.
    return max(0.0, 1.0 - ((ratio - 0.5) ** 2) * 1.5)


def mask_connectedness(mask: np.ndarray) -> float:
    """Fraction of mask area that lies in its largest connected component.

    A clean character mask is one connected blob; a fragmented mask
    (character split by an obstacle, or two characters bleeding into one box)
    scores low.
    """
    if mask.size == 0 or mask.sum() == 0:
        return 0.0
    binary = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return 0.0
    # stats[0] is the background component; pick the largest non-bg.
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size == 0:
        return 0.0
    return float(areas.max() / binary.sum())


# ---------------------------------------------------------------------------
# Universal quality gate (Fase 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityVerdict:
    passed: bool
    reasons: tuple[str, ...]   # empty when passed
    width: int                 # bbox size in original frame pixels
    height: int
    aspect: float              # width / height
    edge_sharpness: float      # Laplacian variance over Canny-edge pixels at canonical size
    edge_pixels: int


def edge_masked_sharpness(crop_rgb: np.ndarray, canonical_side: int = 256) -> tuple[float, int]:
    """Laplacian variance measured only around Canny edges.

    Plain Laplacian variance (``sharpness``) punishes cel-shaded close-ups:
    large flat skin/hair areas have no texture, so a perfectly sharp frame
    scores low. Restricting the statistic to pixels next to detected edges
    measures how crisp the *lines* are, which is what blur destroys. The crop
    is first resized to ``canonical_side`` so the value does not depend on
    how large the character is in the frame. Returns ``(value, edge_pixels)``;
    ``(0.0, 0)`` for a degenerate or edge-free crop.
    """
    if crop_rgb.size == 0 or min(crop_rgb.shape[:2]) < 3:
        return 0.0, 0
    h, w = crop_rgb.shape[:2]
    scale = canonical_side / max(h, w)
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    if scale != 1.0:
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (nw, nh), interpolation=interp)
    edges = cv2.Canny(gray, 50, 150)
    mask = cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0
    n = int(mask.sum())
    if n == 0:
        return 0.0, 0
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap[mask].var()), n


def assess_crop(
    frame_rgb: np.ndarray, bbox: tuple[int, int, int, int], cfg: QualityConfig,
) -> QualityVerdict:
    """Hard gate for one detection. Never raises on degenerate boxes."""
    fh, fw = frame_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
    bw, bh = max(0, x2 - x1), max(0, y2 - y1)
    aspect = bw / bh if bh else 0.0
    reasons: list[str] = []
    if bw == 0 or bh == 0:
        return QualityVerdict(False, ("empty_box",), bw, bh, aspect, 0.0, 0)
    edge, n_edge = edge_masked_sharpness(frame_rgb[y1:y2, x1:x2], cfg.canonical_side)
    if bw < cfg.min_width or bh < cfg.min_height:
        reasons.append("too_small")
    if aspect < cfg.min_aspect or aspect > cfg.max_aspect:
        reasons.append("bad_aspect")
    if cfg.min_edge_sharpness > 0 and edge < cfg.min_edge_sharpness:
        reasons.append("blurry")
    if cfg.min_edge_pixels > 0 and n_edge < cfg.min_edge_pixels:
        reasons.append("flat")
    return QualityVerdict(not reasons, tuple(reasons), bw, bh, aspect, edge, n_edge)


# ---------------------------------------------------------------- calibration sheet (Fase 6)

SHEET_BANDS = (0, 50, 100, 150, 200, 300, 450, 700, 1000, 2000)


def calibration_sheet(project, out_path, *, per_band: int = 12, seed: int = 0) -> dict[str, int]:
    """Write an HTML contact sheet of crops grouped by ``edge_sharpness`` band.

    The blur threshold (``quality.min_edge_sharpness``) has no value that is right for every
    show, and the project ships it at 0 (measure only, Daftar Periksa butir 18). Open the
    sheet, find the band where crops start to look unusably soft, and set the threshold to
    that band's lower bound (UI: Settings > thresholds, or ``thresholds_overrides``). Crops
    are evenly sampled per band (seeded), each captioned with its value and status.
    """
    import html
    import os
    import random
    from pathlib import Path

    from neme_anima.storage.db import connect

    out = Path(out_path)
    rng = random.Random(seed)
    sections: list[str] = []
    counts: dict[str, int] = {}
    with connect(project.db_path) as conn:
        for lo, hi in zip(SHEET_BANDS, SHEET_BANDS[1:] + (float("inf"),), strict=True):
            rows = conn.execute(
                "SELECT filename, status, edge_sharpness, crop_path FROM detections "
                "WHERE edge_sharpness > 0 AND edge_sharpness >= ? AND edge_sharpness < ?",
                (lo, hi if hi != float("inf") else 1e18)).fetchall()
            label = f"{lo}-{hi}" if hi != float("inf") else f"{lo}+"
            counts[label] = len(rows)
            pick = rng.sample(rows, min(per_band, len(rows)))
            cells = []
            for r in sorted(pick, key=lambda r: r["edge_sharpness"]):
                src = os.path.relpath(project.root / r["crop_path"], out.parent).replace("\\", "/")
                cells.append(
                    f'<figure><img loading="lazy" src="{html.escape(src)}" height="160">'
                    f'<figcaption>{r["edge_sharpness"]:.0f} &middot; {html.escape(r["status"])}'
                    f'</figcaption></figure>')
            sections.append(f"<h2>edge_sharpness {label} &mdash; {len(rows)} crops</h2>"
                            f'<div class="row">{"".join(cells) or "<p>(none)</p>"}</div>')
        zero = conn.execute("SELECT COUNT(*) FROM detections WHERE edge_sharpness <= 0"
                            ).fetchone()[0]
    page = ("<!doctype html><meta charset=utf-8><title>blur calibration</title>"
            "<style>body{font:14px sans-serif;background:#111;color:#ddd;margin:16px}"
            ".row{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0;text-align:center}"
            "img{background:#000}h2{margin:24px 0 8px}</style>"
            "<h1>Blur threshold calibration</h1><p>Find the band where crops start to look "
            "unusably soft; set <code>quality.min_edge_sharpness</code> to that band's lower "
            f"bound. {zero} crops have no measurable edges (value 0) and are not shown.</p>"
            + "".join(sections))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    counts["zero"] = zero
    return counts

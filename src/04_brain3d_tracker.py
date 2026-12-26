"""
3D Brain Metastasis Reconstruction, Longitudinal Tracking & Growth Forecasting Engine.

Capabilities:
    1. Loads either preprocessed BraTS-MET `.npz` volumes (`image`, `mask`) or 3D model
       prediction bundles (`t1c`, `brain_mask`, `gt_mask`, `pred_mask`, `pred_probs`).
    2. Extracts patient-specific 1:1 3D anatomical meshes (translucent glass brain, edema,
       tumor core) directly from the patient's own MRI via bounding-box Marching Cubes.
    3. Tracks individual metastases across longitudinal scans using Hungarian assignment
       (spatial IoU + centroid distance) and classifies clinical status
       (Baseline / Growing / Stable / Shrinking / New) + Volume Doubling Time (VDT).
    4. Fits a weighted damped log-linear volumetric growth model per lesion and generates
       gradual multi-step 3D forecast shells (e.g., +15d, +30d, +45d, +60d) with uncertainty bounds.
    5. Supports real-time translucent Previous-Scan / Reference Overlay directly on the 3D brain
       (toggleable ON/OFF with adjustable transparency) so growth and shrinkage between
       consecutive scans or forecasts can be inspected simultaneously in 3D.
    6. Generates interactive Plotly WebGL 3D scenes with direct surface hover tooltips,
       frame-by-frame timeline controls, live per-scan clinical metadata cards, 2D volume
       trajectory charts, and self-contained standalone HTML reports.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import datetime
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label
from scipy.optimize import linear_sum_assignment
from skimage.measure import marching_cubes


# =============================================================================
# 1. Color Palettes & Data Structures
# =============================================================================

STATUS_COLORS: dict[str, str] = {
    "Baseline": "#38BDF8",    # Sky Blue
    "Growing": "#FF3B30",     # Red (Progression >= +25%)
    "Stable": "#FFCC00",      # Gold (-25% < delta < +25%)
    "Shrinking": "#34C759",   # Green (Response <= -25%)
    "New": "#E040FB",         # Magenta (Newly detected lesion)
}

ANATOMY_COLORS: dict[str, str] = {
    "Edema": "#FACC15",       # Yellow (BraTS label 2)
    "Necrosis": "#EF4444",    # Red    (BraTS label 1)
    "Enhancing": "#10B981",   # Green  (BraTS label 3)
}

GHOST_OVERLAY_COLOR = "#67E8F9"  # Bright translucent cyan for previous/reference scan


@dataclass
class LesionInstance:
    local_id: int
    track_id: str
    time_day: float
    voxels: int
    volume_cc: float
    et_volume_cc: float
    necrosis_volume_cc: float
    diameter_mm: float
    centroid_vox: tuple[float, float, float]
    centroid_mm: tuple[float, float, float]
    status: str = "Baseline"
    pct_change_prev: Optional[float] = None
    pct_change_base: Optional[float] = None
    vdt_days: Optional[float] = None
    mask: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool), repr=False)


@dataclass
class TimepointScan:
    label: str
    day: float
    brain_mask: np.ndarray
    seg_mask: np.ndarray
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0)
    scan_date: Optional[str] = None
    t1c: Optional[np.ndarray] = None
    gt_mask: Optional[np.ndarray] = None
    pred_probs: Optional[np.ndarray] = None
    is_simulated: bool = False
    lesions: list[LesionInstance] = field(default_factory=list)


@dataclass
class ForecastResult:
    track_id: str
    last_day: float
    forecast_day: float
    last_volume_cc: float
    predicted_volume_cc: float
    lower_volume_cc: float
    upper_volume_cc: float
    daily_growth_rate: float
    vdt_days: Optional[float]
    trend_label: str
    centroid_mm: tuple[float, float, float]
    forecast_mask: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool), repr=False)


@dataclass
class GradualForecastStep:
    step_index: int
    horizon_days: float
    forecast_day: float
    forecast_date: str
    label: str
    results: list[ForecastResult]


# =============================================================================
# 2. Volume Loading, Dates & Spatial Utilities
# =============================================================================

def _offset_date(base_date_iso: str, days_offset: float) -> str:
    d0 = datetime.date.fromisoformat(base_date_iso)
    return (d0 + datetime.timedelta(days=int(round(days_offset)))).isoformat()


def spacing_from_affine(affine: Optional[np.ndarray]) -> tuple[float, float, float]:
    """Extract physical voxel spacing (mm) from a 4x4 NIfTI affine matrix."""
    if affine is None or affine.shape != (4, 4):
        return (1.0, 1.0, 1.0)
    sp = np.linalg.norm(affine[:3, :3], axis=0)
    sp = np.where(sp > 1e-4, sp, 1.0)
    return (float(sp[0]), float(sp[1]), float(sp[2]))


def load_scan_npz(
    npz_path: Path,
    label: str = "T0 · Baseline",
    day: float = 0.0,
    scan_date: Optional[str] = None,
    mask_source: str = "auto",
    prob_threshold: float = 0.5,
) -> TimepointScan:
    """
    Load either a preprocessed BraTS volume (.npz with 'image' and 'mask') or a
    3D model prediction bundle (.npz with 't1c', 'brain_mask', 'gt_mask', 'pred_mask').
    """
    with np.load(npz_path) as data:
        keys = set(data.files)
        affine = data["cropped_affine"] if "cropped_affine" in keys else None
        spacing = spacing_from_affine(affine)

        if "pred_mask" in keys:
            t1c = data["t1c"].astype(np.float32) if "t1c" in keys else None
            brain_mask = data["brain_mask"].astype(np.uint8)
            gt_mask = data["gt_mask"].astype(np.uint8) if "gt_mask" in keys else None
            pred_probs = data["pred_probs"].astype(np.float32) if "pred_probs" in keys else None

            if mask_source == "gt" and gt_mask is not None:
                seg_mask = gt_mask.copy()
            elif pred_probs is not None and abs(prob_threshold - 0.5) > 1e-4:
                seg_mask = np.zeros(pred_probs.shape[1:], dtype=np.uint8)
                seg_mask[pred_probs[0] >= prob_threshold] = 2
                seg_mask[pred_probs[1] >= prob_threshold] = 1
                seg_mask[pred_probs[2] >= prob_threshold] = 3
            else:
                seg_mask = data["pred_mask"].astype(np.uint8)
        elif "image" in keys and "mask" in keys:
            image = data["image"]
            t1c = image[1].astype(np.float32)
            brain_mask = (np.abs(image).sum(axis=0) > 1e-4).astype(np.uint8)
            gt_mask = data["mask"].astype(np.uint8)
            seg_mask = gt_mask.copy()
            pred_probs = None
        else:
            raise ValueError(f"Unsupported .npz format at {npz_path}. Found keys: {sorted(keys)}")

    return TimepointScan(
        label=label,
        day=float(day),
        scan_date=scan_date,
        brain_mask=brain_mask,
        seg_mask=seg_mask,
        spacing_mm=spacing,
        t1c=t1c,
        gt_mask=gt_mask,
        pred_probs=pred_probs,
        is_simulated=False,
    )


def scale_binary_mask_to_volume(
    mask: np.ndarray,
    target_voxels: int,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    brain_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Morphologically dilate or erode a 3D binary mask via signed Euclidean distance transform
    with exact centroid-prioritized tie-breaking so tiny metastases match target_voxels accurately.
    """
    mask_bool = mask.astype(bool)
    cur_vox = int(mask_bool.sum())
    if target_voxels <= 0:
        return np.zeros_like(mask_bool)
    if cur_vox == 0 or cur_vox == target_voxels:
        return mask_bool.copy()

    coords = np.argwhere(mask_bool)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    r_cur = (3.0 * cur_vox / (4.0 * math.pi)) ** (1.0 / 3.0)
    r_tgt = (3.0 * target_voxels / (4.0 * math.pi)) ** (1.0 / 3.0)
    pad = max(8, int(math.ceil(abs(r_tgt - r_cur) * 2.5)) + 4)

    slices = tuple(
        slice(max(0, int(mins[a]) - pad), min(mask_bool.shape[a], int(maxs[a]) + pad + 1))
        for a in range(3)
    )
    sub_mask = mask_bool[slices]
    sub_brain = brain_mask[slices].astype(bool) if brain_mask is not None else None
    centroid = np.argwhere(sub_mask).mean(axis=0)
    sp_arr = np.array(spacing_mm, dtype=np.float64)

    if target_voxels > cur_vox:
        dist_out = distance_transform_edt(~sub_mask, sampling=spacing_mm)
        valid = (~sub_mask) if sub_brain is None else ((~sub_mask) & sub_brain)
        cand_coords = np.argwhere(valid)
        if len(cand_coords) == 0:
            return mask_bool.copy()
        needed = min(target_voxels - cur_vox, len(cand_coords))
        d_vals = dist_out[valid]
        c_dist = np.linalg.norm((cand_coords - centroid) * sp_arr, axis=1)
        order = np.lexsort((c_dist, d_vals))[:needed]
        chosen = cand_coords[order]
        new_sub = sub_mask.copy()
        new_sub[chosen[:, 0], chosen[:, 1], chosen[:, 2]] = True
    else:
        dist_in = distance_transform_edt(sub_mask, sampling=spacing_mm)
        cand_coords = np.argwhere(sub_mask)
        remove_n = min(cur_vox - target_voxels, len(cand_coords))
        d_vals = dist_in[sub_mask]
        c_dist = np.linalg.norm((cand_coords - centroid) * sp_arr, axis=1)
        order = np.lexsort((-c_dist, d_vals))[:remove_n]
        chosen = cand_coords[order]
        new_sub = sub_mask.copy()
        new_sub[chosen[:, 0], chosen[:, 1], chosen[:, 2]] = False

    out = np.zeros_like(mask_bool)
    out[slices] = new_sub
    return out


# =============================================================================
# 3. 3D Surface Mesh Extraction & Hover-Preserving Merging
# =============================================================================

def extract_surface_mesh(
    binary_mask: np.ndarray,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    step_size: Optional[int] = None,
    smooth_sigma: float = 0.6,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """
    Extract a smoothed, compact 3D triangular mesh inside the tight bounding box of a mask.
    Uses adaptive step_size (1 for tiny lesions, 2 for large volumes) and 0.1 mm rounding
    so standalone HTML files remain lightweight and smooth in WebGL.
    """
    mask_bool = binary_mask.astype(bool)
    vox_count = int(mask_bool.sum())
    if vox_count == 0:
        return None

    if step_size is None:
        step_size = 2 if vox_count >= 700 else 1

    coords = np.argwhere(mask_bool)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    pad = max(3, int(math.ceil(smooth_sigma * 3)) + 2)

    sub = mask_bool[mins[0]:maxs[0] + 1, mins[1]:maxs[1] + 1, mins[2]:maxs[2] + 1]
    padded = np.pad(sub.astype(np.float32), pad_width=pad, mode="constant", constant_values=0.0)

    vol = gaussian_filter(padded, sigma=smooth_sigma) if smooth_sigma > 0 else padded
    level = 0.5
    if vol.max() <= level:
        vol = padded
        step_size = 1

    try:
        verts, faces, _, _ = marching_cubes(vol, level=level, spacing=spacing_mm, step_size=step_size)
    except (ValueError, RuntimeError):
        verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=spacing_mm, step_size=1)

    offset_mm = (mins.astype(np.float32) - float(pad)) * np.array(spacing_mm, dtype=np.float32)
    verts = np.round(verts.astype(np.float32) + offset_mm, 1)
    return verts, faces.astype(np.int32)


def merge_meshes_with_hover(
    items: list[tuple[Optional[tuple[np.ndarray, np.ndarray]], str]],
) -> Optional[tuple[np.ndarray, np.ndarray, list[str]]]:
    """
    Merge multiple (mesh, hover_text) pairs into one WebGL Mesh3d buffer while preserving
    per-vertex clinical tooltips so hovering directly over ANY lesion surface displays its data.
    """
    valid = [(m, txt) for m, txt in items if m is not None and len(m[0]) > 0 and len(m[1]) > 0]
    if not valid:
        return None
    all_v, all_f, all_t = [], [], []
    offset = 0
    for (v, f), txt in valid:
        all_v.append(v)
        all_f.append(f + offset)
        all_t.extend([txt] * len(v))
        offset += len(v)
    return np.vstack(all_v), np.vstack(all_f), all_t


# =============================================================================
# 4. Lesion Instance Extraction & Longitudinal Tracking
# =============================================================================

def extract_lesion_instances(
    seg_mask: np.ndarray,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    time_day: float = 0.0,
    min_voxels: int = 5,
) -> list[LesionInstance]:
    """Extract 26-connected Tumor Core (labels 1 & 3) lesions sorted from largest to smallest."""
    tc_mask = (seg_mask == 1) | (seg_mask == 3)
    if not tc_mask.any():
        return []

    lbl, n_comp = cc_label(tc_mask, structure=np.ones((3, 3, 3), dtype=int))
    voxel_vol_mm3 = float(spacing_mm[0] * spacing_mm[1] * spacing_mm[2])
    instances: list[LesionInstance] = []

    for cid in range(1, n_comp + 1):
        comp_mask = lbl == cid
        vox = int(comp_mask.sum())
        if vox < min_voxels:
            continue

        coords = np.argwhere(comp_mask)
        c_vox = tuple(float(x) for x in coords.mean(axis=0))
        c_mm = tuple(float(c_vox[i] * spacing_mm[i]) for i in range(3))

        vol_mm3 = vox * voxel_vol_mm3
        vol_cc = vol_mm3 / 1000.0
        et_cc = int((comp_mask & (seg_mask == 3)).sum()) * voxel_vol_mm3 / 1000.0
        nec_cc = int((comp_mask & (seg_mask == 1)).sum()) * voxel_vol_mm3 / 1000.0
        diam_mm = float(2.0 * ((3.0 * vol_mm3) / (4.0 * math.pi)) ** (1.0 / 3.0))

        instances.append(
            LesionInstance(
                local_id=cid,
                track_id="",
                time_day=time_day,
                voxels=vox,
                volume_cc=vol_cc,
                et_volume_cc=et_cc,
                necrosis_volume_cc=nec_cc,
                diameter_mm=diam_mm,
                centroid_vox=c_vox,
                centroid_mm=c_mm,
                mask=comp_mask,
            )
        )

    instances.sort(key=lambda item: item.volume_cc, reverse=True)
    return instances


def track_lesions_over_time(
    scans: list[TimepointScan],
    max_centroid_dist_mm: float = 18.0,
    change_threshold_pct: float = 25.0,
    min_abs_change_cc: float = 0.015,
    min_voxels: int = 5,
    default_start_date: str = "2026-01-15",
) -> tuple[list[TimepointScan], pd.DataFrame]:
    """
    Match metastases longitudinally across sorted TimepointScans via Hungarian assignment
    using combined Euclidean centroid distance and 3D spatial IoU overlap.
    """
    scans_sorted = sorted(scans, key=lambda s: s.day)
    base_day = scans_sorted[0].day if scans_sorted else 0.0
    base_date = scans_sorted[0].scan_date or default_start_date if scans_sorted else default_start_date

    next_track_num = 1
    track_history: dict[str, list[LesionInstance]] = {}
    records: list[dict] = []

    for t_idx, scan in enumerate(scans_sorted):
        if not scan.scan_date:
            scan.scan_date = _offset_date(base_date, scan.day - base_day)

        lesions = extract_lesion_instances(
            scan.seg_mask, spacing_mm=scan.spacing_mm, time_day=scan.day, min_voxels=min_voxels
        )
        scan.lesions = lesions

        if t_idx == 0:
            for les in lesions:
                les.track_id = f"L{next_track_num}"
                next_track_num += 1
                les.status = "Baseline"
                track_history[les.track_id] = [les]
        else:
            prev_tracks = [hist[-1] for hist in track_history.values()]
            matched_curr: set[int] = set()

            if prev_tracks and lesions:
                cost = np.full((len(prev_tracks), len(lesions)), 1e6, dtype=np.float64)
                for i, p_les in enumerate(prev_tracks):
                    p_c = np.array(p_les.centroid_mm)
                    for j, c_les in enumerate(lesions):
                        c_c = np.array(c_les.centroid_mm)
                        dist = float(np.linalg.norm(p_c - c_c))
                        inter = int(np.logical_and(p_les.mask, c_les.mask).sum())
                        union = int(np.logical_or(p_les.mask, c_les.mask).sum())
                        iou = inter / max(union, 1)
                        if iou > 0.01 or dist <= max_centroid_dist_mm:
                            cost[i, j] = dist - 10.0 * iou

                row_ind, col_ind = linear_sum_assignment(cost)
                for r, c in zip(row_ind, col_ind):
                    if cost[r, c] < 1e5:
                        prev_les = prev_tracks[r]
                        curr_les = lesions[c]
                        matched_curr.add(c)

                        tid = prev_les.track_id
                        base_les = track_history[tid][0]
                        curr_les.track_id = tid

                        abs_delta = curr_les.volume_cc - prev_les.volume_cc
                        pct_prev = 100.0 * abs_delta / max(prev_les.volume_cc, 1e-6)
                        pct_base = 100.0 * (curr_les.volume_cc - base_les.volume_cc) / max(base_les.volume_cc, 1e-6)
                        curr_les.pct_change_prev = pct_prev
                        curr_les.pct_change_base = pct_base

                        dt = curr_les.time_day - prev_les.time_day
                        if dt > 0 and curr_les.volume_cc > prev_les.volume_cc * 1.02:
                            curr_les.vdt_days = float(
                                dt * math.log(2.0) / math.log(curr_les.volume_cc / max(prev_les.volume_cc, 1e-6))
                            )

                        if pct_prev >= change_threshold_pct and abs_delta >= min_abs_change_cc:
                            curr_les.status = "Growing"
                        elif pct_prev <= -change_threshold_pct and abs_delta <= -min_abs_change_cc:
                            curr_les.status = "Shrinking"
                        else:
                            curr_les.status = "Stable"

                        track_history[tid].append(curr_les)

            for j, curr_les in enumerate(lesions):
                if j not in matched_curr:
                    curr_les.track_id = f"L{next_track_num}"
                    next_track_num += 1
                    curr_les.status = "New"
                    track_history[curr_les.track_id] = [curr_les]

        for les in lesions:
            records.append({
                "timepoint": scan.label,
                "scan_date": scan.scan_date,
                "day": scan.day,
                "track_id": les.track_id,
                "status": les.status,
                "volume_cc": round(les.volume_cc, 4),
                "et_volume_cc": round(les.et_volume_cc, 4),
                "necrosis_volume_cc": round(les.necrosis_volume_cc, 4),
                "diameter_mm": round(les.diameter_mm, 2),
                "pct_change_prev": None if les.pct_change_prev is None else round(les.pct_change_prev, 1),
                "pct_change_base": None if les.pct_change_base is None else round(les.pct_change_base, 1),
                "vdt_days": None if les.vdt_days is None else round(les.vdt_days, 1),
                "cx_mm": round(les.centroid_mm[0], 1),
                "cy_mm": round(les.centroid_mm[1], 1),
                "cz_mm": round(les.centroid_mm[2], 1),
            })

    return scans_sorted, pd.DataFrame(records)


# =============================================================================
# 5. Volumetric Growth Forecasting (Single & Gradual Multi-Step)
# =============================================================================

def forecast_longitudinal_series(
    scans: list[TimepointScan],
    horizon_days: float = 60.0,
    max_daily_rate: float = 0.025,
) -> list[ForecastResult]:
    """Fit a weighted damped log-linear volumetric growth model per active metastasis."""
    if not scans:
        return []
    latest_scan = scans[-1]
    voxel_vol_mm3 = float(latest_scan.spacing_mm[0] * latest_scan.spacing_mm[1] * latest_scan.spacing_mm[2])

    tracks: dict[str, list[LesionInstance]] = {}
    for sc in scans:
        for les in sc.lesions:
            tracks.setdefault(les.track_id, []).append(les)

    results: list[ForecastResult] = []
    for les in latest_scan.lesions:
        hist = tracks[les.track_id]
        times = np.array([h.time_day for h in hist], dtype=np.float64)
        vols = np.array([max(h.volume_cc, 1e-4) for h in hist], dtype=np.float64)

        if len(hist) >= 2 and (times[-1] - times[0]) > 1e-3:
            log_v = np.log(vols)
            weights = np.linspace(1.0, 2.0, len(hist))
            slope, _ = np.polyfit(times, log_v, deg=1, w=weights)
            rate = float(np.clip(slope, -max_daily_rate, max_daily_rate))
            eff_dt = horizon_days * 0.85
            pred_cc = float(vols[-1] * math.exp(rate * eff_dt))
            rate_unc = abs(rate) * 0.25 + 0.002
            low_cc = float(vols[-1] * math.exp((rate - rate_unc) * eff_dt))
            high_cc = float(vols[-1] * math.exp((rate + rate_unc) * eff_dt))
        else:
            rate = 0.006 if les.status == "New" else 0.0
            eff_dt = horizon_days * 0.85
            pred_cc = float(vols[-1] * math.exp(rate * eff_dt))
            low_cc = float(vols[-1] * math.exp((rate - 0.004) * eff_dt))
            high_cc = float(vols[-1] * math.exp((rate + 0.008) * eff_dt))

        pred_cc = float(np.clip(pred_cc, 0.0, vols[-1] * 4.0))
        low_cc = float(np.clip(low_cc, 0.0, pred_cc))
        high_cc = float(np.clip(high_cc, pred_cc, vols[-1] * 5.0))

        vdt = float(math.log(2.0) / rate) if rate > 1e-4 else None
        rel_change = (pred_cc - vols[-1]) / max(vols[-1], 1e-6)
        if rel_change >= 0.15:
            trend = "Projected Growth"
        elif rel_change <= -0.15:
            trend = "Projected Shrinkage"
        else:
            trend = "Projected Stable"

        target_voxels = max(1, int(round((pred_cc * 1000.0) / voxel_vol_mm3)))
        f_mask = scale_binary_mask_to_volume(
            les.mask,
            target_voxels=target_voxels,
            spacing_mm=latest_scan.spacing_mm,
            brain_mask=latest_scan.brain_mask,
        )

        results.append(
            ForecastResult(
                track_id=les.track_id,
                last_day=latest_scan.day,
                forecast_day=latest_scan.day + horizon_days,
                last_volume_cc=float(vols[-1]),
                predicted_volume_cc=pred_cc,
                lower_volume_cc=low_cc,
                upper_volume_cc=high_cc,
                daily_growth_rate=rate,
                vdt_days=vdt,
                trend_label=trend,
                centroid_mm=les.centroid_mm,
                forecast_mask=f_mask,
            )
        )

    return results


def build_gradual_forecast_steps(
    scans: list[TimepointScan],
    horizon_days: float = 60.0,
    num_steps: int = 4,
    default_start_date: str = "2026-01-15",
) -> list[GradualForecastStep]:
    """Generate intermediate forecast stages (e.g., +15d, +30d, +45d, +60d) for smooth visualization."""
    if not scans or horizon_days <= 0:
        return []
    latest = scans[-1]
    latest_date = latest.scan_date or _offset_date(default_start_date, latest.day)
    n = max(1, int(num_steps))

    steps: list[GradualForecastStep] = []
    for k in range(1, n + 1):
        h = round(horizon_days * k / n, 1)
        f_day = latest.day + h
        f_date = _offset_date(latest_date, h)
        res = forecast_longitudinal_series(scans, horizon_days=h)
        steps.append(
            GradualForecastStep(
                step_index=k,
                horizon_days=h,
                forecast_day=f_day,
                forecast_date=f_date,
                label=f"Forecast +{int(round(h))}d ({f_date})",
                results=res,
            )
        )
    return steps


# =============================================================================
# 6. Realistic Demo Longitudinal Generator (for Single-Timepoint BraTS Scans)
# =============================================================================

def simulate_longitudinal_series(
    base_scan: TimepointScan,
    days: tuple[float, ...] = (0.0, 45.0, 90.0),
    start_date: str = "2026-01-15",
    add_new_lesion_at_last: bool = True,
    seed: int = 42,
) -> list[TimepointScan]:
    """
    Generate a clinically realistic multi-timepoint demonstration series from a single BraTS scan
    (Growing, Shrinking, Stable trajectories + optional New metastasis at final scan).
    All synthetic follow-up scans are explicitly marked `is_simulated=True`.
    """
    rng = np.random.default_rng(seed)
    base_lesions = extract_lesion_instances(
        base_scan.seg_mask, spacing_mm=base_scan.spacing_mm, time_day=days[0]
    )
    patterns = [
        [1.0, 1.38, 1.92],  # Aggressive progression
        [1.0, 0.72, 0.45],  # Treatment response
        [1.0, 1.06, 0.96],  # Stable lesion
        [1.0, 1.28, 1.65],  # Moderate progression
    ]

    edema_base = base_scan.seg_mask == 2
    brain_bool = base_scan.brain_mask.astype(bool)

    new_lesion_mask = None
    if add_new_lesion_at_last and brain_bool.any():
        dist_inside = distance_transform_edt(brain_bool)
        candidates = np.argwhere((dist_inside >= 12) & (base_scan.seg_mask == 0))
        if len(candidates) > 0:
            center = candidates[int(rng.integers(0, len(candidates)))]
            zz, yy, xx = np.ogrid[:brain_bool.shape[0], :brain_bool.shape[1], :brain_bool.shape[2]]
            sphere = ((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2) <= 4.0 ** 2
            new_lesion_mask = sphere & brain_bool

    series: list[TimepointScan] = []
    for idx, day in enumerate(days):
        s_date = _offset_date(start_date, day - days[0])
        if idx == 0:
            series.append(
                TimepointScan(
                    label=f"T0 · Baseline ({s_date})",
                    day=float(day),
                    scan_date=s_date,
                    brain_mask=base_scan.brain_mask,
                    seg_mask=base_scan.seg_mask.copy(),
                    spacing_mm=base_scan.spacing_mm,
                    t1c=base_scan.t1c,
                    gt_mask=base_scan.gt_mask,
                    pred_probs=base_scan.pred_probs,
                    is_simulated=False,
                )
            )
            continue

        new_seg = np.zeros_like(base_scan.seg_mask, dtype=np.uint8)
        if edema_base.any():
            ed_factor = 1.0 + 0.12 * idx
            ed_scaled = scale_binary_mask_to_volume(
                edema_base,
                int(edema_base.sum() * ed_factor),
                spacing_mm=base_scan.spacing_mm,
                brain_mask=brain_bool,
            )
            new_seg[ed_scaled] = 2

        for l_idx, les in enumerate(base_lesions):
            pat = patterns[l_idx % len(patterns)]
            factor = pat[min(idx, len(pat) - 1)]
            tgt_vox = max(6, int(round(les.voxels * factor)))
            scaled_tc = scale_binary_mask_to_volume(
                les.mask,
                target_voxels=tgt_vox,
                spacing_mm=base_scan.spacing_mm,
                brain_mask=brain_bool,
            )
            new_seg[scaled_tc] = 3
            nec_orig = les.mask & (base_scan.seg_mask == 1)
            if nec_orig.sum() >= 5:
                nec_scaled = scale_binary_mask_to_volume(
                    nec_orig,
                    max(4, int(round(nec_orig.sum() * factor))),
                    spacing_mm=base_scan.spacing_mm,
                    brain_mask=scaled_tc,
                )
                new_seg[nec_scaled & scaled_tc] = 1

        if idx == len(days) - 1 and new_lesion_mask is not None:
            new_seg[new_lesion_mask] = 3

        series.append(
            TimepointScan(
                label=f"T{idx} · Follow-Up ({s_date})",
                day=float(day),
                scan_date=s_date,
                brain_mask=base_scan.brain_mask,
                seg_mask=new_seg,
                spacing_mm=base_scan.spacing_mm,
                t1c=base_scan.t1c,
                is_simulated=True,
            )
        )

    return series


# =============================================================================
# 7. Hover Formatting, Clinical Narratives & Interactive 3D Brain Builder
# =============================================================================

def _format_lesion_hover(
    les: LesionInstance,
    scan_date: Optional[str],
    forecast_item: Optional[ForecastResult] = None,
    is_forecast_frame: bool = False,
) -> str:
    lines = [
        f"<b>Lesion {les.track_id}</b> ({les.status})",
        f"Date: {scan_date or 'N/A'} (Day {int(round(les.time_day))})",
        f"Volume: <b>{les.volume_cc:.3f} cc</b> | Diam: {les.diameter_mm:.1f} mm",
        f"ET: {les.et_volume_cc:.3f} cc | Necrosis: {les.necrosis_volume_cc:.3f} cc",
    ]
    if les.pct_change_prev is not None:
        lines.append(f"Delta Prev: <b>{les.pct_change_prev:+.1f}%</b> | Base: {les.pct_change_base:+.1f}%")
    if les.vdt_days is not None:
        lines.append(f"Doubling Time (VDT): <b>{les.vdt_days:.1f} d</b>")
    if forecast_item is not None:
        delta_f = 100.0 * (forecast_item.predicted_volume_cc - forecast_item.last_volume_cc) / max(
            forecast_item.last_volume_cc, 1e-6
        )
        hdr = "Forecast (This Step)" if is_forecast_frame else "Forecast"
        lines.append(
            f"{hdr} Day {int(round(forecast_item.forecast_day))}: "
            f"<b>{forecast_item.predicted_volume_cc:.3f} cc</b> ({delta_f:+.1f}%)"
        )
    return "<br>".join(lines)


def _format_ghost_hover(
    prev_les: LesionInstance,
    prev_scan_label: str,
    prev_scan_date: Optional[str],
    curr_vol_cc: Optional[float] = None,
    curr_label: str = "Current",
) -> str:
    lines = [
        f"<b>Previous Scan Ghost — Lesion {prev_les.track_id}</b>",
        f"Reference Scan: {prev_scan_label} ({prev_scan_date or 'N/A'})",
        f"Previous Volume: <b>{prev_les.volume_cc:.3f} cc</b> | Diam: {prev_les.diameter_mm:.1f} mm",
    ]
    if curr_vol_cc is not None:
        delta = 100.0 * (curr_vol_cc - prev_les.volume_cc) / max(prev_les.volume_cc, 1e-6)
        lines.append(f"Compared to {curr_label}: <b>{curr_vol_cc:.3f} cc ({delta:+.1f}%)</b>")
    return "<br>".join(lines)


def _format_forecast_shell_hover(fr: ForecastResult, forecast_date: str) -> str:
    delta_f = 100.0 * (fr.predicted_volume_cc - fr.last_volume_cc) / max(fr.last_volume_cc, 1e-6)
    vdt_str = "Not growing" if fr.vdt_days is None else f"{fr.vdt_days:.1f} d"
    return "<br>".join([
        f"<b>Forecast Projected Shell — {fr.track_id}</b>",
        f"Target: {forecast_date} (Day {int(round(fr.forecast_day))})",
        f"Latest Measured: {fr.last_volume_cc:.3f} cc -> <b>{fr.predicted_volume_cc:.3f} cc ({delta_f:+.1f}%)</b>",
        f"95% Band: {fr.lower_volume_cc:.3f}–{fr.upper_volume_cc:.3f} cc | VDT: {vdt_str}",
    ])


def _make_mesh_trace(
    mesh: Optional[tuple[np.ndarray, np.ndarray]],
    name: str,
    color: str,
    opacity: float,
    hover_texts: Optional[list[str]] = None,
    showlegend: bool = True,
    visible: bool | str = True,
) -> go.Mesh3d:
    if mesh is None:
        return go.Mesh3d(
            x=[], y=[], z=[], i=[], j=[], k=[],
            name=name,
            color=color,
            opacity=opacity,
            showlegend=showlegend,
            visible=visible,
            hoverinfo="skip",
        )
    v, f = mesh
    kwargs: dict = dict(
        x=v[:, 0].tolist(), y=v[:, 1].tolist(), z=v[:, 2].tolist(),
        i=f[:, 0].tolist(), j=f[:, 1].tolist(), k=f[:, 2].tolist(),
        name=name,
        color=color,
        opacity=opacity,
        showlegend=showlegend,
        visible=visible,
        lighting=dict(ambient=0.55, diffuse=0.80, specular=0.35, roughness=0.45),
        lightposition=dict(x=120, y=220, z=180),
    )
    if hover_texts is not None:
        kwargs["text"] = hover_texts
        kwargs["hovertemplate"] = "%{text}<extra></extra>"
        kwargs["hoverlabel"] = dict(
            bgcolor="rgba(15, 23, 42, 0.96)",
            bordercolor=color,
            font=dict(color="#F8FAFC", size=12),
            align="left",
        )
    else:
        kwargs["hoverinfo"] = "skip"
    return go.Mesh3d(**kwargs)


def _make_lesion_marker_traces(
    lesions: list[LesionInstance],
    scan_date: Optional[str],
    forecast_map: Optional[dict[str, ForecastResult]] = None,
    is_forecast_frame: bool = False,
    max_visible_labels: int = 12,
) -> tuple[go.Scatter3d, go.Scatter3d]:
    """Elevated Scatter3d markers positioned just above each lesion's top pole."""
    if not lesions:
        empty1 = go.Scatter3d(x=[], y=[], z=[], mode="markers+text", name="Key Lesion Labels", showlegend=True)
        empty2 = go.Scatter3d(
            x=[], y=[], z=[], mode="markers+text", name="Extra Lesion Labels", visible="legendonly", showlegend=True
        )
        return empty1, empty2

    ranked = sorted(lesions, key=lambda l: (1 if l.status == "New" else 0, l.volume_cc), reverse=True)
    key_ids = {l.track_id for l in ranked[:max_visible_labels]}

    def build_scatter(subset: list[LesionInstance], name: str, visible: bool | str) -> go.Scatter3d:
        xs, ys, zs, texts, hovers, colors = [], [], [], [], [], []
        for les in subset:
            radius_mm = max(2.2, les.diameter_mm * 0.5)
            xs.append(round(les.centroid_mm[0], 1))
            ys.append(round(les.centroid_mm[1], 1))
            zs.append(round(les.centroid_mm[2] + radius_mm + 2.0, 1))
            texts.append(les.track_id)
            colors.append(STATUS_COLORS.get(les.status, "#FFFFFF"))
            f_item = forecast_map.get(les.track_id) if forecast_map else None
            hovers.append(_format_lesion_hover(les, scan_date, f_item, is_forecast_frame))

        return go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="markers+text",
            text=texts,
            textposition="top center",
            textfont=dict(color="#F8FAFC", size=11),
            marker=dict(size=5.5, color=colors, line=dict(color="#0F172A", width=1.2)),
            hovertext=hovers,
            hovertemplate="%{hovertext}<extra></extra>",
            hoverlabel=dict(
                bgcolor="rgba(15, 23, 42, 0.96)",
                bordercolor="#38BDF8",
                font=dict(color="#F8FAFC", size=12),
                align="left",
            ),
            name=name,
            visible=visible,
            showlegend=True,
        )

    key_subset = [l for l in lesions if l.track_id in key_ids]
    rem_subset = [l for l in lesions if l.track_id not in key_ids]
    tr_key = build_scatter(key_subset, f"Key Lesion Labels (Top {len(key_subset)})", True)
    tr_rem = build_scatter(rem_subset, f"Extra Lesion Labels (+{len(rem_subset)})", "legendonly")
    return tr_key, tr_rem


def _build_frame_metadata_list(
    scans: list[TimepointScan],
    gradual_steps: list[GradualForecastStep],
) -> list[dict]:
    """Build structured clinical summaries (including Previous-Scan comparison reference) per frame."""
    meta: list[dict] = []
    base_total = sum(l.volume_cc for l in scans[0].lesions) if scans else 0.0

    for idx, sc in enumerate(scans):
        tot_vol = sum(l.volume_cc for l in sc.lesions)
        counts = {st: sum(1 for l in sc.lesions if l.status == st) for st in STATUS_COLORS}
        pct_base = None if idx == 0 or base_total <= 1e-6 else 100.0 * (tot_vol - base_total) / base_total
        largest = sc.lesions[0] if sc.lesions else None

        if idx == 0:
            badge = "Baseline Real MRI"
            badge_cls = "real"
            overlay_ref = "None (Baseline Scan)"
            has_overlay = False
            narrative = (
                f"Initial baseline MRI captured on {sc.scan_date} (Day {int(round(sc.day))}). "
                f"Detected {len(sc.lesions)} distinct brain metastases with a combined tumor core volume of "
                f"{tot_vol:.3f} cc"
                + (
                    f" (largest lesion: {largest.track_id} at {largest.volume_cc:.3f} cc, "
                    f"equivalent diameter {largest.diameter_mm:.1f} mm). "
                    if largest else ". "
                )
                + "This establishes the baseline reference geometry for subsequent scans."
            )
        else:
            prev_sc = scans[idx - 1]
            badge = "Simulated Follow-Up MRI" if sc.is_simulated else "Clinical Follow-Up MRI"
            badge_cls = "sim" if sc.is_simulated else "real"
            overlay_ref = f"{prev_sc.label} (Day {int(round(prev_sc.day))})"
            has_overlay = True
            pct_str = f"{pct_base:+.1f}%" if pct_base is not None else "N/A"
            narrative = (
                f"Follow-up MRI at Day {int(round(sc.day))} ({sc.scan_date}), directly overlaid against "
                f"previous scan {prev_sc.scan_date} (translucent cyan ghost when Comparison Overlay is ON). "
                f"Tracking {len(sc.lesions)} active metastases with total burden {tot_vol:.3f} cc ({pct_str} vs baseline): "
                f"{counts['Growing']} Growing (>=+25%), {counts['Stable']} Stable, "
                f"{counts['Shrinking']} Shrinking (<=-25%), and {counts['New']} Newly emerged."
            )

        meta.append({
            "frame_name": sc.label,
            "short_label": f"T{idx} · {sc.scan_date}",
            "title": sc.label,
            "scan_date": sc.scan_date or "N/A",
            "day": int(round(sc.day)),
            "stage_badge": badge,
            "stage_class": badge_cls,
            "has_overlay": has_overlay,
            "overlay_ref": overlay_ref,
            "is_forecast": False,
            "lesion_count": len(sc.lesions),
            "total_vol_cc": round(tot_vol, 3),
            "pct_vs_base": "Baseline" if pct_base is None else f"{pct_base:+.1f}%",
            "counts": counts,
            "narrative": narrative,
        })

    if scans and gradual_steps:
        latest = scans[-1]
        latest_vol = sum(l.volume_cc for l in latest.lesions)
        for st in gradual_steps:
            proj_vol = sum(r.predicted_volume_cc for r in st.results)
            low_vol = sum(r.lower_volume_cc for r in st.results)
            high_vol = sum(r.upper_volume_cc for r in st.results)
            pct_from_latest = 100.0 * (proj_vol - latest_vol) / max(latest_vol, 1e-6)
            pct_from_base = None if base_total <= 1e-6 else 100.0 * (proj_vol - base_total) / base_total
            n_grow = sum(1 for r in st.results if r.trend_label == "Projected Growth")
            n_shrink = sum(1 for r in st.results if r.trend_label == "Projected Shrinkage")
            n_stable = sum(1 for r in st.results if r.trend_label == "Projected Stable")

            narrative = (
                f"Gradual Growth Forecast Stage {st.step_index}/{len(gradual_steps)} — "
                f"+{int(round(st.horizon_days))} days beyond the latest MRI (Target Date: {st.forecast_date}, "
                f"Day {int(round(st.forecast_day))}). Projected total burden reaches {proj_vol:.3f} cc "
                f"(95% band: {low_vol:.3f}–{high_vol:.3f} cc; {pct_from_latest:+.1f}% vs {latest.scan_date}). "
                f"With Comparison Overlay ON, the translucent cyan ghost marks the last measured scan ({latest.scan_date}) "
                f"directly underneath the pink projected volume ({n_grow} growing, {n_stable} stable, {n_shrink} shrinking)."
            )

            meta.append({
                "frame_name": st.label,
                "short_label": f"+{int(round(st.horizon_days))}d · {st.forecast_date}",
                "title": f"Gradual Forecast +{int(round(st.horizon_days))} Days ({st.forecast_date})",
                "scan_date": st.forecast_date,
                "day": int(round(st.forecast_day)),
                "stage_badge": f"Gradual Forecast (+{int(round(st.horizon_days))}d)",
                "stage_class": "forecast",
                "has_overlay": True,
                "overlay_ref": f"Latest Measured: {latest.label}",
                "is_forecast": True,
                "lesion_count": len(st.results),
                "total_vol_cc": round(proj_vol, 3),
                "pct_vs_base": "N/A" if pct_from_base is None else f"{pct_from_base:+.1f}%",
                "counts": {"Growing": n_grow, "Stable": n_stable, "Shrinking": n_shrink, "New": 0, "Baseline": 0},
                "narrative": narrative,
            })

    return meta


def build_interactive_3d_figure(
    scans: list[TimepointScan],
    forecasts: Optional[list[ForecastResult]] = None,
    gradual_forecast_steps: Optional[list[GradualForecastStep]] = None,
    patient_id: str = "Patient",
    color_mode: str = "status",
    brain_opacity: float = 0.12,
    show_edema: bool = True,
    show_forecast_halo: bool = True,
    show_previous_overlay: bool = True,
    overlay_opacity: float = 0.34,
    brain_step_size: int = 3,
    selected_index: Optional[int] = None,
    enable_animation: bool = True,
    max_visible_labels: int = 12,
) -> tuple[go.Figure, list[dict]]:
    """
    Build an interactive dark-mode 3D Plotly glass-brain visualization with:
      - Patient-specific 1:1 MRI brain shell stored ONCE at trace index 0.
      - Direct per-lesion hover cards on BOTH 3D lesion meshes AND elevated markers.
      - Simultaneous Previous-Scan / Latest-Measured Ghost Overlay (trace index 7)
        for direct visual delta comparison (toggleable ON/OFF with translucent X-ray mode).
      - Gradual multi-step forecast animation frames (+15d, +30d, +45d, +60d).
    """
    if not scans:
        raise ValueError("At least one TimepointScan is required.")

    if gradual_forecast_steps is None and forecasts:
        last_sc = scans[-1]
        h_days = max(1.0, forecasts[0].forecast_day - last_sc.day)
        f_date = _offset_date(last_sc.scan_date or "2026-01-15", h_days)
        gradual_forecast_steps = [
            GradualForecastStep(
                step_index=1,
                horizon_days=h_days,
                forecast_day=forecasts[0].forecast_day,
                forecast_date=f_date,
                label=f"Forecast +{int(round(h_days))}d ({f_date})",
                results=forecasts,
            )
        ]
    gradual_steps = gradual_forecast_steps or []
    final_forecasts = gradual_steps[-1].results if gradual_steps else (forecasts or [])
    final_forecast_map = {f.track_id: f for f in final_forecasts}

    ref_scan = scans[selected_index] if selected_index is not None else scans[-1]
    brain_mesh = extract_surface_mesh(
        ref_scan.brain_mask, spacing_mm=ref_scan.spacing_mm, step_size=brain_step_size, smooth_sigma=1.5
    )

    if brain_mesh is not None:
        v_min = brain_mesh[0].min(axis=0) - 6.0
        v_max = brain_mesh[0].max(axis=0) + 6.0
    else:
        v_min = np.array([0.0, 0.0, 0.0])
        v_max = np.array([180.0, 180.0, 150.0])

    frame_meta = _build_frame_metadata_list(scans, gradual_steps if show_forecast_halo else [])

    def make_hud_annotation(m: dict) -> list[dict]:
        cmp_note = f"  |  Ghost Ref: {m['overlay_ref']}" if m.get("has_overlay") else ""
        return [
            dict(
                text=(
                    f"<b>{m['title']}</b>  |  Day {m['day']}  |  "
                    f"Lesions: <b>{m['lesion_count']}</b>  |  "
                    f"Total Burden: <b>{m['total_vol_cc']:.3f} cc</b> ({m['pct_vs_base']}){cmp_note}"
                ),
                x=0.01,
                y=0.985,
                xref="paper",
                yref="paper",
                xanchor="left",
                yanchor="top",
                showarrow=False,
                bgcolor="rgba(15, 23, 42, 0.88)",
                bordercolor="#38BDF8" if m["stage_class"] != "forecast" else "#FB7185",
                borderwidth=1,
                borderpad=6,
                font=dict(color="#F8FAFC", size=11.5),
            )
        ]

    # --- Mode A: Single-Timepoint Anatomical Tissue or GT-vs-Prediction ---
    if color_mode in ("anatomy", "gt_vs_pred"):
        traces: list[go.BaseTraceType] = [
            _make_mesh_trace(brain_mesh, "Patient Brain (1:1 MRI)", "#94A3B8", brain_opacity)
        ]
        if color_mode == "anatomy":
            if show_edema:
                ed_mesh = extract_surface_mesh(
                    ref_scan.seg_mask == 2, spacing_mm=ref_scan.spacing_mm, step_size=2, smooth_sigma=0.8
                )
                traces.append(_make_mesh_trace(ed_mesh, "Peritumoral Edema", ANATOMY_COLORS["Edema"], 0.20))
            nec_items = [
                (
                    extract_surface_mesh(l.mask & (ref_scan.seg_mask == 1), ref_scan.spacing_mm, None, 0.55),
                    _format_lesion_hover(l, ref_scan.scan_date, final_forecast_map.get(l.track_id)),
                )
                for l in ref_scan.lesions
            ]
            et_items = [
                (
                    extract_surface_mesh(l.mask & (ref_scan.seg_mask == 3), ref_scan.spacing_mm, None, 0.55),
                    _format_lesion_hover(l, ref_scan.scan_date, final_forecast_map.get(l.track_id)),
                )
                for l in ref_scan.lesions
            ]
            m_nec = merge_meshes_with_hover(nec_items)
            m_et = merge_meshes_with_hover(et_items)
            traces.append(_make_mesh_trace(
                None if m_nec is None else (m_nec[0], m_nec[1]),
                "Necrosis (Label 1)", ANATOMY_COLORS["Necrosis"], 0.90,
                hover_texts=None if m_nec is None else m_nec[2],
            ))
            traces.append(_make_mesh_trace(
                None if m_et is None else (m_et[0], m_et[1]),
                "Enhancing Tumor (Label 3)", ANATOMY_COLORS["Enhancing"], 0.86,
                hover_texts=None if m_et is None else m_et[2],
            ))
        else:
            pred_items = [
                (
                    extract_surface_mesh(l.mask, ref_scan.spacing_mm, None, 0.55),
                    _format_lesion_hover(l, ref_scan.scan_date, final_forecast_map.get(l.track_id)),
                )
                for l in ref_scan.lesions
            ]
            m_pred = merge_meshes_with_hover(pred_items)
            traces.append(_make_mesh_trace(
                None if m_pred is None else (m_pred[0], m_pred[1]),
                "Model Prediction (Tumor Core)", "#10B981", 0.82,
                hover_texts=None if m_pred is None else m_pred[2],
            ))
            if ref_scan.gt_mask is not None:
                gt_tc = (ref_scan.gt_mask == 1) | (ref_scan.gt_mask == 3)
                gt_mesh = extract_surface_mesh(gt_tc, spacing_mm=ref_scan.spacing_mm, step_size=None, smooth_sigma=0.6)
                traces.append(_make_mesh_trace(gt_mesh, "Ground Truth (Tumor Core)", "#38BDF8", 0.32))

        tr_key, tr_rem = _make_lesion_marker_traces(
            ref_scan.lesions, ref_scan.scan_date, final_forecast_map, False, max_visible_labels
        )
        traces.extend([tr_key, tr_rem])
        fig = go.Figure(data=traces)
        title_text = f"3D Patient-Specific Brain Metastases — {patient_id} | {ref_scan.label}"
        init_annotations = make_hud_annotation(frame_meta[selected_index or 0]) if frame_meta else []
    else:
        # --- Mode B: Longitudinal Clinical Status + Previous-Scan Ghost Overlay + Gradual Forecast ---
        # Fixed Trace Slot Map (11 traces total):
        #   0: Patient Brain (1:1 MRI) [STATIC]
        #   1: Peritumoral Edema
        #   2..6: Lesions by Status (Baseline, Growing, Stable, Shrinking, New)
        #   7: Previous Scan / Reference Overlay (Ghost) [TOGGLEABLE]
        #   8: Forecast Projected Volume
        #   9: Key Lesion Labels (Top N)
        #   10: Extra Lesion Labels (legendonly)
        status_order = ["Baseline", "Growing", "Stable", "Shrinking", "New"]
        brain_trace = _make_mesh_trace(brain_mesh, "Patient Brain (1:1 MRI)", "#94A3B8", brain_opacity)

        # Cache per-scan lesion meshes once so reusing a scan as a ghost overlay is instant
        lesion_mesh_cache: dict[tuple[int, str], Optional[tuple[np.ndarray, np.ndarray]]] = {}
        for s_idx, sc in enumerate(scans):
            for les in sc.lesions:
                lesion_mesh_cache[(s_idx, les.track_id)] = extract_surface_mesh(
                    les.mask, spacing_mm=sc.spacing_mm, step_size=None, smooth_sigma=0.55
                )

        def build_dynamic_traces(
            scan_idx: int,
            prev_scan_idx: Optional[int] = None,
            forecast_step: Optional[GradualForecastStep] = None,
        ) -> list[go.BaseTraceType]:
            scan = scans[scan_idx]
            is_f_frame = forecast_step is not None
            step_f_map = {r.track_id: r for r in forecast_step.results} if forecast_step else final_forecast_map
            has_ghost = (prev_scan_idx is not None) or is_f_frame
            dyn_traces: list[go.BaseTraceType] = []

            # Slot 1: Edema
            ed_mesh = (
                extract_surface_mesh(scan.seg_mask == 2, spacing_mm=scan.spacing_mm, step_size=2, smooth_sigma=0.8)
                if show_edema
                else None
            )
            dyn_traces.append(_make_mesh_trace(ed_mesh, "Peritumoral Edema", ANATOMY_COLORS["Edema"], 0.14))

            # Slots 2..6: Current scan lesions (on Forecast frames, keep empty so Pink Forecast + Cyan Ghost stay crisp)
            if is_f_frame:
                for st in status_order:
                    dyn_traces.append(_make_mesh_trace(None, f"Lesions: {st}", STATUS_COLORS[st], 0.90))
            else:
                active_op = 0.50 if (show_previous_overlay and has_ghost) else 0.90
                for st in status_order:
                    st_items = [
                        (
                            lesion_mesh_cache.get((scan_idx, les.track_id)),
                            _format_lesion_hover(les, scan.scan_date, step_f_map.get(les.track_id), False),
                        )
                        for les in scan.lesions
                        if les.status == st
                    ]
                    merged = merge_meshes_with_hover(st_items)
                    dyn_traces.append(
                        _make_mesh_trace(
                            None if merged is None else (merged[0], merged[1]),
                            f"Lesions: {st}",
                            STATUS_COLORS[st],
                            active_op,
                            hover_texts=None if merged is None else merged[2],
                        )
                    )

            # Slot 7: Previous Scan / Reference Overlay (Ghost)
            ghost_mesh_merged = None
            if is_f_frame:
                ghost_items = [
                    (
                        lesion_mesh_cache.get((scan_idx, les.track_id)),
                        _format_ghost_hover(
                            les,
                            scan.label,
                            scan.scan_date,
                            curr_vol_cc=step_f_map[les.track_id].predicted_volume_cc if les.track_id in step_f_map else None,
                            curr_label=f"Forecast +{int(round(forecast_step.horizon_days))}d",
                        ),
                    )
                    for les in scan.lesions
                ]
                ghost_mesh_merged = merge_meshes_with_hover(ghost_items)
            elif prev_scan_idx is not None:
                prev_sc = scans[prev_scan_idx]
                curr_vol_map = {l.track_id: l.volume_cc for l in scan.lesions}
                ghost_items = [
                    (
                        lesion_mesh_cache.get((prev_scan_idx, p_les.track_id)),
                        _format_ghost_hover(
                            p_les,
                            prev_sc.label,
                            prev_sc.scan_date,
                            curr_vol_cc=curr_vol_map.get(p_les.track_id),
                            curr_label=scan.label,
                        ),
                    )
                    for p_les in prev_sc.lesions
                ]
                ghost_mesh_merged = merge_meshes_with_hover(ghost_items)

            ghost_vis: bool | str = True if show_previous_overlay else "legendonly"
            dyn_traces.append(
                _make_mesh_trace(
                    None if ghost_mesh_merged is None else (ghost_mesh_merged[0], ghost_mesh_merged[1]),
                    "Previous Scan Overlay (Ghost)",
                    GHOST_OVERLAY_COLOR,
                    overlay_opacity,
                    hover_texts=None if ghost_mesh_merged is None else ghost_mesh_merged[2],
                    visible=ghost_vis,
                )
            )

            # Slot 8: Gradual Forecast Projected Volume
            if forecast_step is not None and show_forecast_halo:
                f_items = [
                    (
                        extract_surface_mesh(r.forecast_mask, spacing_mm=scan.spacing_mm, step_size=None, smooth_sigma=0.65),
                        _format_forecast_shell_hover(r, forecast_step.forecast_date),
                    )
                    for r in forecast_step.results
                    if r.forecast_mask.any()
                ]
                merged_f = merge_meshes_with_hover(f_items)
                forecast_op = 0.48 if show_previous_overlay else 0.86
                dyn_traces.append(
                    _make_mesh_trace(
                        None if merged_f is None else (merged_f[0], merged_f[1]),
                        "Forecast Projected Volume",
                        "#FB7185",
                        forecast_op,
                        hover_texts=None if merged_f is None else merged_f[2],
                    )
                )
            else:
                dyn_traces.append(
                    _make_mesh_trace(None, "Forecast Projected Volume", "#FB7185", 0.48)
                )

            # Slots 9 & 10: Key Lesion Labels (visible) + Extra Lesion Labels (legendonly)
            tr_key, tr_rem = _make_lesion_marker_traces(
                scan.lesions, scan.scan_date, step_f_map, is_f_frame, max_visible_labels
            )
            dyn_traces.extend([tr_key, tr_rem])
            return dyn_traces

        if enable_animation and (len(scans) > 1 or (show_forecast_halo and gradual_steps)):
            frames: list[go.Frame] = []
            slider_steps: list[dict] = []
            dyn_indices = list(range(1, 11))  # Static brain_trace remains at index 0

            for idx, sc in enumerate(scans):
                prev_idx = idx - 1 if idx > 0 else None
                d_traces = build_dynamic_traces(idx, prev_scan_idx=prev_idx, forecast_step=None)
                m = frame_meta[idx]
                frames.append(
                    go.Frame(
                        name=sc.label,
                        data=d_traces,
                        traces=dyn_indices,
                        layout=go.Layout(annotations=make_hud_annotation(m)),
                    )
                )
                slider_steps.append({
                    "label": m["short_label"],
                    "method": "animate",
                    "args": [[sc.label], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}],
                })

            if show_forecast_halo and gradual_steps:
                last_s_idx = len(scans) - 1
                for step_i, f_step in enumerate(gradual_steps):
                    m = frame_meta[len(scans) + step_i]
                    d_traces = build_dynamic_traces(last_s_idx, prev_scan_idx=None, forecast_step=f_step)
                    frames.append(
                        go.Frame(
                            name=f_step.label,
                            data=d_traces,
                            traces=dyn_indices,
                            layout=go.Layout(annotations=make_hud_annotation(m)),
                        )
                    )
                    slider_steps.append({
                        "label": m["short_label"],
                        "method": "animate",
                        "args": [[f_step.label], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}],
                    })

            init_idx = len(scans) - 1
            init_annotations = make_hud_annotation(frame_meta[init_idx])
            fig = go.Figure(data=[brain_trace, *frames[init_idx].data], frames=frames)
            fig.update_layout(
                sliders=[
                    dict(
                        active=init_idx,
                        x=0.04,
                        len=0.92,
                        y=0.01,
                        pad=dict(t=12, b=6),
                        bgcolor="#1E293B",
                        activebgcolor="#38BDF8",
                        font=dict(color="#E2E8F0", size=11),
                        currentvalue=dict(prefix="Active Scan: ", font=dict(color="#38BDF8", size=13)),
                        steps=slider_steps,
                    )
                ],
            )
        else:
            idx = selected_index if selected_index is not None else len(scans) - 1
            prev_idx = idx - 1 if idx > 0 else None
            f_step = gradual_steps[-1] if (show_forecast_halo and gradual_steps and idx == len(scans) - 1) else None
            fig = go.Figure(
                data=[brain_trace, *build_dynamic_traces(idx, prev_scan_idx=prev_idx, forecast_step=f_step)]
            )
            init_annotations = make_hud_annotation(frame_meta[idx]) if frame_meta else []

        sim_tag = " [Simulated Longitudinal Demo]" if any(s.is_simulated for s in scans) else ""
        title_text = f"3D Patient-Specific Brain Metastases Tracker — {patient_id}{sim_tag}"

    fig.update_layout(
        title=dict(text=title_text, font=dict(color="#F8FAFC", size=16), x=0.015, y=0.98),
        annotations=init_annotations,
        hovermode="closest",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font=dict(color="#E2E8F0"),
        height=720,
        margin=dict(l=0, r=0, t=54, b=20),
        legend=dict(
            title=dict(text="Click to Toggle Layers", font=dict(color="#94A3B8", size=11)),
            bgcolor="rgba(15, 23, 42, 0.88)",
            bordercolor="#334155",
            borderwidth=1,
            font=dict(color="#F1F5F9", size=11),
            x=0.99,
            y=0.95,
            xanchor="right",
        ),
        scene=dict(
            bgcolor="#0B1120",
            aspectmode="data",
            xaxis=dict(
                title="X — Left/Right (mm)", range=[float(v_min[0]), float(v_max[0])],
                showbackground=False, gridcolor="#1E293B", zerolinecolor="#334155",
            ),
            yaxis=dict(
                title="Y — Post/Ant (mm)", range=[float(v_min[1]), float(v_max[1])],
                showbackground=False, gridcolor="#1E293B", zerolinecolor="#334155",
            ),
            zaxis=dict(
                title="Z — Inf/Sup (mm)", range=[float(v_min[2]), float(v_max[2])],
                showbackground=False, gridcolor="#1E293B", zerolinecolor="#334155",
            ),
            camera=dict(eye=dict(x=1.55, y=1.35, z=0.85)),
        ),
    )
    return fig, frame_meta


def build_volume_trajectory_figure(
    tracking_df: pd.DataFrame,
    gradual_steps: list[GradualForecastStep],
    patient_id: str = "Patient",
    max_individual_lines: int = 10,
) -> go.Figure:
    """Plot longitudinal per-lesion and total tumor burden curves with gradual forecast trajectory."""
    fig = go.Figure()
    if tracking_df.empty:
        return fig

    palette = ["#38BDF8", "#F43F5E", "#10B981", "#F59E0B", "#A855F7", "#EC4899", "#14B8A6", "#FB923C", "#84CC16", "#06B6D4"]

    latest_day = tracking_df["day"].max()
    top_tids = (
        tracking_df[tracking_df["day"] == latest_day]
        .sort_values("volume_cc", ascending=False)["track_id"]
        .head(max_individual_lines)
        .tolist()
    )

    for idx, tid in enumerate(top_tids):
        grp_s = tracking_df[tracking_df["track_id"] == tid].sort_values("day")
        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=grp_s["day"],
                y=grp_s["volume_cc"],
                mode="lines+markers",
                name=f"Lesion {tid}",
                line=dict(color=color, width=2.6),
                marker=dict(size=8),
                customdata=grp_s[["scan_date", "status"]].values,
                hovertemplate=(
                    f"<b>Lesion {tid}</b><br>"
                    "Date: %{customdata[0]} (Day %{x})<br>"
                    "Status: %{customdata[1]}<br>"
                    "Volume: <b>%{y:.3f} cc</b><extra></extra>"
                ),
            )
        )

        step_pts = []
        for st in gradual_steps:
            match = next((r for r in st.results if r.track_id == tid), None)
            if match is not None:
                step_pts.append((st.forecast_day, st.forecast_date, match))
        if step_pts:
            last_vol = float(grp_s["volume_cc"].iloc[-1])
            last_d = float(grp_s["day"].iloc[-1])
            fx = [last_d] + [p[0] for p in step_pts]
            fy = [last_vol] + [p[2].predicted_volume_cc for p in step_pts]
            f_upper = [last_vol] + [p[2].upper_volume_cc for p in step_pts]
            f_lower = [last_vol] + [p[2].lower_volume_cc for p in step_pts]
            f_dates = [str(grp_s["scan_date"].iloc[-1])] + [p[1] for p in step_pts]

            fig.add_trace(
                go.Scatter(
                    x=fx, y=fy,
                    mode="lines+markers",
                    name=f"{tid} Forecast",
                    line=dict(color=color, width=2.0, dash="dash"),
                    marker=dict(symbol="diamond", size=7, color=color),
                    customdata=f_dates,
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{tid} Gradual Forecast</b><br>"
                        "Target Date: %{customdata} (Day %{x})<br>"
                        "Projected Volume: <b>%{y:.3f} cc</b><extra></extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=fx + fx[::-1],
                    y=f_upper + f_lower[::-1],
                    fill="toself",
                    fillcolor=color,
                    opacity=0.11,
                    line=dict(width=0),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    total_df = (
        tracking_df.groupby("day", as_index=False)
        .agg(volume_cc=("volume_cc", "sum"), scan_date=("scan_date", "first"))
        .sort_values("day")
    )
    fig.add_trace(
        go.Scatter(
            x=total_df["day"],
            y=total_df["volume_cc"],
            mode="lines+markers",
            name="Total Tumor Burden (All Lesions)",
            line=dict(color="#FFFFFF", width=3.2, dash="dot"),
            marker=dict(size=9, symbol="square"),
            customdata=total_df["scan_date"],
            hovertemplate="<b>Total Tumor Burden</b><br>Date: %{customdata} (Day %{x})<br>Volume: <b>%{y:.3f} cc</b><extra></extra>",
        )
    )
    if gradual_steps:
        last_total = float(total_df["volume_cc"].iloc[-1])
        last_d = float(total_df["day"].iloc[-1])
        tx = [last_d] + [st.forecast_day for st in gradual_steps]
        ty = [last_total] + [sum(r.predicted_volume_cc for r in st.results) for st in gradual_steps]
        tdates = [str(total_df["scan_date"].iloc[-1])] + [st.forecast_date for st in gradual_steps]
        fig.add_trace(
            go.Scatter(
                x=tx, y=ty,
                mode="lines+markers",
                name="Total Burden Gradual Forecast",
                line=dict(color="#FB7185", width=3.0, dash="dash"),
                marker=dict(size=9, symbol="star"),
                customdata=tdates,
                hovertemplate="<b>Total Projected Burden</b><br>Target Date: %{customdata} (Day %{x})<br>Volume: <b>%{y:.3f} cc</b><extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Longitudinal Tumor Volume Curves & Gradual Forecast (Top {len(top_tids)} Lesions + Total) — {patient_id}",
            font=dict(color="#F8FAFC", size=15),
        ),
        xaxis_title="Timeline (Days from Baseline MRI)",
        yaxis_title="Tumor Core Volume (cc)",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0F172A",
        font=dict(color="#E2E8F0"),
        height=430,
        hovermode="closest",
        xaxis=dict(gridcolor="#1E293B"),
        yaxis=dict(gridcolor="#1E293B", rangemode="tozero"),
        legend=dict(bgcolor="rgba(15, 23, 42, 0.85)", bordercolor="#334155", borderwidth=1),
    )
    return fig


def export_standalone_html(
    fig_3d: go.Figure,
    fig_traj: go.Figure,
    frame_meta: list[dict],
    tracking_df: pd.DataFrame,
    gradual_steps: list[GradualForecastStep],
    patient_id: str,
    out_path: Path,
    is_simulated: bool = False,
    initial_frame_idx: int = 0,
    initial_overlay_on: bool = True,
    initial_overlay_opacity: float = 0.34,
) -> Path:
    """
    Write a rich, self-contained clinical HTML viewer featuring:
      - Clear explanatory guides (1:1 patient-specific anatomy, color & clinical criteria legend)
      - Interactive Scan-by-Scan Playback Controls (Play Gradually / Pause / Prev / Next / Speed / Direct Scan Pills)
      - Real-Time Simultaneous Comparison Overlay Toggle (ON/OFF + Live Ghost Transparency Slider)
      - Live Scan Inspector Card showing exact scan date, comparison reference, KPIs, and narrative
      - Interactive 3D WebGL Brain with direct surface hover tooltips
      - Longitudinal Volume Trajectory + Gradual Forecast curves and clinical tables
    """
    html_3d = fig_3d.to_html(full_html=False, include_plotlyjs="cdn", div_id="brain3d-plot")
    html_traj = fig_traj.to_html(full_html=False, include_plotlyjs=False, div_id="traj-plot")

    final_forecasts = gradual_steps[-1].results if gradual_steps else []
    f_day_final = int(round(gradual_steps[-1].forecast_day)) if gradual_steps else 0
    f_date_final = gradual_steps[-1].forecast_date if gradual_steps else "N/A"

    f_rows = [
        {
            "Lesion ID": f.track_id,
            "Latest Vol (cc)": round(f.last_volume_cc, 3),
            f"Projected {f_date_final} (Day {f_day_final}, cc)": round(f.predicted_volume_cc, 3),
            "Projected Change": f"{100.0 * (f.predicted_volume_cc - f.last_volume_cc) / max(f.last_volume_cc, 1e-6):+.1f}%",
            "95% Confidence Band (cc)": f"{f.lower_volume_cc:.3f} – {f.upper_volume_cc:.3f}",
            "Est. VDT (days)": "—" if f.vdt_days is None else f"{f.vdt_days:.1f}",
            "Clinical Projection": f.trend_label,
        }
        for f in final_forecasts
    ]
    forecast_table_html = pd.DataFrame(f_rows).to_html(index=False, classes="clinical-table") if f_rows else ""

    track_cols = ["timepoint", "scan_date", "track_id", "status", "volume_cc", "diameter_mm", "pct_change_prev", "vdt_days"]
    track_table_html = (
        tracking_df[track_cols].rename(columns={
            "timepoint": "Scan",
            "scan_date": "Scan Date",
            "track_id": "Lesion",
            "status": "Clinical Status",
            "volume_cc": "Volume (cc)",
            "diameter_mm": "Eq. Diameter (mm)",
            "pct_change_prev": "Change vs Prev (%)",
            "vdt_days": "VDT (days)",
        }).to_html(index=False, classes="clinical-table")
        if not tracking_df.empty
        else ""
    )

    badge = (
        '<span class="badge sim">SIMULATED LONGITUDINAL DEMO (REAL T0 PATIENT MRI)</span>'
        if is_simulated
        else '<span class="badge real">CLINICAL LONGITUDINAL MRI SERIES</span>'
    )

    meta_json = json.dumps(frame_meta, ensure_ascii=False)
    safe_init_idx = max(0, min(initial_frame_idx, max(0, len(frame_meta) - 1)))
    init_overlay_js = "true" if initial_overlay_on else "false"
    init_op_pct = int(round(initial_overlay_opacity * 100))

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>3D Brain Metastasis Tracker — {patient_id}</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px; background: #0B1120; color: #E2E8F0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }}
    .container {{ max-width: 1440px; margin: 0 auto; }}
    .header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; margin-bottom: 18px; }}
    h1 {{ margin: 0 0 6px; font-size: 25px; color: #F8FAFC; }}
    .subtitle {{ margin: 0; color: #94A3B8; font-size: 14px; max-width: 920px; }}
    h2 {{ margin: 0 0 10px; font-size: 18px; color: #38BDF8; }}
    h3 {{ margin: 0 0 8px; font-size: 15px; color: #F1F5F9; }}
    .badge {{ padding: 6px 14px; border-radius: 999px; font-size: 12px; font-weight: 700; white-space: nowrap; }}
    .badge.sim {{ background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid #F59E0B; }}
    .badge.real {{ background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid #10B981; }}
    .badge.forecast {{ background: rgba(251, 113, 133, 0.20); color: #FDA4AF; border: 1px solid #FB7185; }}
    .card {{
      background: #111827; border: 1px solid #1F2937; border-radius: 14px;
      padding: 18px 20px; margin-bottom: 20px; box-shadow: 0 10px 28px rgba(0,0,0,0.35);
    }}
    .info-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; margin-bottom: 20px; }}
    .info-box {{
      background: #0F172A; border: 1px solid #1E293B; border-radius: 12px; padding: 14px 16px;
      font-size: 13.5px; color: #CBD5E1;
    }}
    .legend-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 8px; margin-top: 8px; }}
    .legend-item {{ display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: #E2E8F0; }}
    .swatch {{ width: 12px; height: 12px; border-radius: 3px; flex-shrink: 0; }}
    .timeline-bar {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
      margin-bottom: 14px; padding-bottom: 14px; border-bottom: 1px solid #1F2937;
    }}
    .divider {{ width: 1px; height: 28px; background: #334155; margin: 0 4px; }}
    .btn {{
      background: #1E293B; color: #F8FAFC; border: 1px solid #334155;
      padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 600;
      cursor: pointer; transition: all 0.15s ease;
    }}
    .btn:hover {{ background: #334155; border-color: #38BDF8; }}
    .btn.primary {{ background: #0284C7; border-color: #38BDF8; }}
    .btn.primary:hover {{ background: #0369A1; }}
    .btn.overlay-on {{ background: rgba(6, 182, 212, 0.22); border-color: #67E8F9; color: #CFFAFE; }}
    .btn.overlay-off {{ background: #1E293B; border-color: #475569; color: #94A3B8; }}
    .speed-select {{
      background: #1E293B; color: #E2E8F0; border: 1px solid #334155;
      padding: 8px 10px; border-radius: 8px; font-size: 13px;
    }}
    .slider-inline {{
      display: inline-flex; align-items: center; gap: 8px; font-size: 12.5px; color: #CBD5E1;
      background: #0F172A; border: 1px solid #1E293B; padding: 6px 12px; border-radius: 8px;
    }}
    .slider-inline input[type="range"] {{ accent-color: #67E8F9; width: 95px; cursor: pointer; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
    .pill {{
      background: #0F172A; color: #CBD5E1; border: 1px solid #334155;
      padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
      cursor: pointer; transition: all 0.15s ease;
    }}
    .pill:hover {{ border-color: #38BDF8; color: #F8FAFC; }}
    .pill.active {{ background: #0284C7; color: #FFFFFF; border-color: #38BDF8; }}
    .pill.forecast-pill.active {{ background: #BE123C; border-color: #FB7185; }}
    .scan-inspector {{
      background: #0F172A; border: 1px solid #1E293B; border-left: 4px solid #38BDF8;
      border-radius: 10px; padding: 14px 16px; margin-bottom: 14px;
    }}
    .scan-inspector.is-forecast {{ border-left-color: #FB7185; }}
    .inspector-top {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }}
    .inspector-title {{ font-size: 16px; font-weight: 700; color: #F8FAFC; }}
    .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 10px; margin-bottom: 10px; }}
    .kpi {{ background: #111827; border: 1px solid #1F2937; border-radius: 8px; padding: 8px 12px; }}
    .kpi-label {{ font-size: 11px; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.4px; }}
    .kpi-val {{ font-size: 16px; font-weight: 700; color: #F8FAFC; margin-top: 2px; }}
    .narrative {{ font-size: 13.5px; color: #CBD5E1; margin: 0; }}
    .caption {{ font-size: 13px; color: #94A3B8; margin: 0 0 12px; }}
    .table-wrap {{ overflow-x: auto; max-height: 440px; overflow-y: auto; }}
    .clinical-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    .clinical-table th, .clinical-table td {{
      padding: 8px 12px; border-bottom: 1px solid #1F2937; text-align: left;
    }}
    .clinical-table th {{ background: #1E293B; color: #38BDF8; position: sticky; top: 0; }}
    .clinical-table tr:hover {{ background: #1E293B55; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>Brain Metastasis 3D Longitudinal &amp; Growth Forecast Report — {patient_id}</h1>
        <p class="subtitle">
          Patient-specific 1:1 3D MRI brain reconstruction with lesion-level longitudinal tracking, simultaneous
          previous-scan ghost overlay, volumetric response classification, and gradual multi-step growth forecasting.
        </p>
      </div>
      {badge}
    </div>

    <div class="info-grid">
      <div class="info-box">
        <h3>About This 3D Brain &amp; Simultaneous Comparison Mode</h3>
        <ul style="margin: 6px 0 0; padding-left: 18px;">
          <li><b>1:1 Patient-Specific Anatomy:</b> The translucent brain shell is extracted directly from this exact patient's skull-stripped MRI volume in millimeter coordinates (not a generic template).</li>
          <li><b>Live Overlay (No Back-and-Forth Needed):</b> Toggle <b>Compare Overlay</b> ON to view the previous scan (or latest MRI during Forecast) in translucent cyan <i>at the exact same time</i> as the current scan — growing lesions reveal the prior core inside; shrinking lesions show the prior boundary around them.</li>
          <li><b>Inspect Any Metastasis:</b> Hover directly over any 3D tumor surface, cyan ghost shell, or elevated marker to inspect volume (cc), diameter (mm), % change, doubling time (VDT), and forecast range.</li>
          <li><b>Navigate &amp; Pause Per Scan:</b> Use <b>Play Gradually</b>, <b>Pause</b>, <b>Prev/Next</b>, or click any scan pill below to freeze on a specific date.</li>
        </ul>
      </div>
      <div class="info-box">
        <h3>Color Guide &amp; Clinical Criteria</h3>
        <div class="legend-grid">
          <div class="legend-item"><span class="swatch" style="background:#38BDF8;"></span><b>Baseline:</b> Initial T0 scan</div>
          <div class="legend-item"><span class="swatch" style="background:#FF3B30;"></span><b>Growing:</b> Volume &ge; +25%</div>
          <div class="legend-item"><span class="swatch" style="background:#FFCC00;"></span><b>Stable:</b> Within &plusmn;25%</div>
          <div class="legend-item"><span class="swatch" style="background:#34C759;"></span><b>Shrinking:</b> Volume &le; &minus;25%</div>
          <div class="legend-item"><span class="swatch" style="background:#E040FB;"></span><b>New:</b> Newly emerged lesion</div>
          <div class="legend-item"><span class="swatch" style="background:#67E8F9;"></span><b>Prev/Ref Ghost:</b> Prior scan overlay</div>
          <div class="legend-item"><span class="swatch" style="background:#FB7185;"></span><b>Forecast Shell:</b> Projected volume</div>
          <div class="legend-item"><span class="swatch" style="background:#FACC15;"></span><b>Edema:</b> Surrounding swelling</div>
        </div>
        <p style="margin: 10px 0 0; font-size: 12.5px; color: #94A3B8;">
          <b>VDT (Volume Doubling Time):</b> Estimated days for a growing metastasis to double in volume.
          <b>Forecast Model:</b> Weighted damped log-linear volumetric extrapolation rendered across gradual intermediate time steps.
        </p>
      </div>
    </div>

    <div class="card">
      <h2>Interactive 3D Brain, Live Comparison Overlay &amp; Timeline</h2>
      <div class="timeline-bar">
        <button id="btn-play" class="btn primary" onclick="togglePlay()">▶ Play Gradually</button>
        <button id="btn-prev" class="btn" onclick="stepFrame(-1)">⏮ Prev Scan</button>
        <button id="btn-next" class="btn" onclick="stepFrame(1)">⏭ Next Scan</button>
        <label style="font-size:13px; color:#94A3B8;">Speed:
          <select id="speed-select" class="speed-select" onchange="updateSpeed()">
            <option value="2800">Slow (2.8s)</option>
            <option value="2000" selected>Gradual (2.0s)</option>
            <option value="1200">Faster (1.2s)</option>
          </select>
        </label>
        <span class="divider"></span>
        <button id="btn-overlay" class="btn overlay-on" onclick="toggleOverlay()">👁 Compare Overlay: ON</button>
        <label class="slider-inline">Ghost Opacity:
          <input id="ghost-opacity" type="range" min="15" max="85" value="{init_op_pct}" oninput="updateOverlayOpacity(this.value)" />
          <span id="ghost-op-val">{init_op_pct}%</span>
        </label>
      </div>
      <div id="scan-pills" class="pills"></div>
      <div id="scan-inspector" class="scan-inspector">
        <div class="inspector-top">
          <div id="insp-title" class="inspector-title"></div>
          <span id="insp-badge" class="badge real"></span>
        </div>
        <div class="kpi-row">
          <div class="kpi"><div class="kpi-label">Scan Date</div><div id="kpi-date" class="kpi-val">—</div></div>
          <div class="kpi"><div class="kpi-label">Timeline Day</div><div id="kpi-day" class="kpi-val">—</div></div>
          <div class="kpi"><div class="kpi-label">Comparison Ghost</div><div id="kpi-ref" class="kpi-val" style="font-size:13px; color:#67E8F9;">—</div></div>
          <div class="kpi"><div class="kpi-label">Active Lesions</div><div id="kpi-lesions" class="kpi-val">—</div></div>
          <div class="kpi"><div class="kpi-label">Total Burden</div><div id="kpi-vol" class="kpi-val">—</div></div>
          <div class="kpi"><div class="kpi-label">Change vs Baseline</div><div id="kpi-pct" class="kpi-val">—</div></div>
          <div class="kpi"><div class="kpi-label">Growing / Shrinking</div><div id="kpi-split" class="kpi-val">—</div></div>
        </div>
        <p id="insp-narrative" class="narrative"></p>
      </div>
      {html_3d}
    </div>

    <div class="card">
      <h2>Volumetric Progression &amp; Gradual Forecast Curves</h2>
      <p class="caption">
        Solid lines show measured tumor core volumes (cc) across scans. Dashed segments with shaded bands illustrate
        gradual intermediate forecasts (+15d, +30d, +45d, +60d) and 95% growth uncertainty ranges.
      </p>
      {html_traj}
    </div>

    <div class="card">
      <h2>Projected Lesion Burden Summary (Target: {f_date_final}, Day {f_day_final})</h2>
      <p class="caption">
        Per-lesion volumetric projection sorted from largest to smallest. VDT is reported only for lesions with a positive growth slope.
      </p>
      <div class="table-wrap">{forecast_table_html}</div>

      <h2 style="margin-top:26px;">Full Longitudinal Lesion Measurements</h2>
      <p class="caption">
        Complete scan-by-scan volumetric audit across all tracked metastases (26-connected Tumor Core: Enhancing + Necrotic components).
      </p>
      <div class="table-wrap">{track_table_html}</div>
    </div>
  </div>

  <script>
    const FRAME_META = {meta_json};
    let currentIdx = {safe_init_idx};
    let overlayEnabled = {init_overlay_js};
    let ghostOpacity = {initial_overlay_opacity:.2f};
    let playTimer = null;
    let playIntervalMs = 2000;

    function syncOverlayButton() {{
      const btn = document.getElementById('btn-overlay');
      if (!btn) return;
      if (overlayEnabled) {{
        btn.textContent = '👁 Compare Overlay: ON';
        btn.className = 'btn overlay-on';
      }} else {{
        btn.textContent = '👁 Compare Overlay: OFF';
        btn.className = 'btn overlay-off';
      }}
    }}

    function applyOverlayState() {{
      const gd = document.getElementById('brain3d-plot');
      if (!gd || !window.Plotly || !FRAME_META.length) return;
      const m = FRAME_META[currentIdx];
      const activeHasGhost = overlayEnabled && m.has_overlay;

      // Trace index 7: Previous Scan / Reference Ghost Overlay
      Plotly.restyle(gd, {{
        visible: overlayEnabled ? true : 'legendonly',
        opacity: ghostOpacity
      }}, [7]);

      // Trace indices 2..6 (Status Lesions) & 8 (Forecast Volume):
      // Semi-translucent (0.48-0.50) when Ghost Overlay is active so inner/outer changes are simultaneously visible;
      // crisp solid (0.86-0.90) when Overlay is OFF or on Baseline T0.
      const lesionOp = activeHasGhost ? 0.50 : 0.90;
      const forecastOp = activeHasGhost ? 0.48 : 0.86;
      Plotly.restyle(gd, {{ opacity: lesionOp }}, [2, 3, 4, 5, 6]);
      Plotly.restyle(gd, {{ opacity: forecastOp }}, [8]);
    }}

    function toggleOverlay() {{
      overlayEnabled = !overlayEnabled;
      syncOverlayButton();
      applyOverlayState();
      updateInspector(currentIdx);
    }}

    function updateOverlayOpacity(valPct) {{
      ghostOpacity = Math.max(0.15, Math.min(0.85, parseInt(valPct, 10) / 100.0));
      document.getElementById('ghost-op-val').textContent = valPct + '%';
      if (!overlayEnabled) {{
        overlayEnabled = true;
        syncOverlayButton();
      }}
      applyOverlayState();
    }}

    function renderPills() {{
      const wrap = document.getElementById('scan-pills');
      wrap.innerHTML = '';
      FRAME_META.forEach((m, idx) => {{
        const btn = document.createElement('button');
        btn.className = 'pill' + (m.stage_class === 'forecast' ? ' forecast-pill' : '') + (idx === currentIdx ? ' active' : '');
        btn.textContent = m.short_label;
        btn.onclick = () => {{ pausePlay(); goToFrame(idx); }};
        wrap.appendChild(btn);
      }});
    }}

    function updateInspector(idx) {{
      if (!FRAME_META.length) return;
      const m = FRAME_META[idx];
      const box = document.getElementById('scan-inspector');
      box.className = 'scan-inspector' + (m.stage_class === 'forecast' ? ' is-forecast' : '');
      document.getElementById('insp-title').textContent = m.title;
      const badge = document.getElementById('insp-badge');
      badge.textContent = m.stage_badge;
      badge.className = 'badge ' + m.stage_class;
      document.getElementById('kpi-date').textContent = m.scan_date;
      document.getElementById('kpi-day').textContent = 'Day ' + m.day;
      document.getElementById('kpi-ref').textContent = (overlayEnabled && m.has_overlay) ? m.overlay_ref : (m.has_overlay ? 'Hidden (OFF)' : 'None (T0)');
      document.getElementById('kpi-lesions').textContent = m.lesion_count;
      document.getElementById('kpi-vol').textContent = m.total_vol_cc.toFixed(3) + ' cc';
      document.getElementById('kpi-pct').textContent = m.pct_vs_base;
      document.getElementById('kpi-split').textContent = m.counts.Growing + ' ↑  /  ' + m.counts.Shrinking + ' ↓';
      document.getElementById('insp-narrative').textContent = m.narrative;
      renderPills();
    }}

    function goToFrame(idx) {{
      if (!FRAME_META.length) return;
      currentIdx = ((idx % FRAME_META.length) + FRAME_META.length) % FRAME_META.length;
      const gd = document.getElementById('brain3d-plot');
      if (gd && window.Plotly && gd._transitionData && gd._transitionData._frames && gd._transitionData._frames.length) {{
        Plotly.animate(gd, [FRAME_META[currentIdx].frame_name], {{
          mode: 'immediate',
          frame: {{ duration: 0, redraw: true }},
          transition: {{ duration: 0 }}
        }}).then(() => {{
          applyOverlayState();
        }});
        Plotly.relayout(gd, {{ 'sliders[0].active': currentIdx }});
      }}
      updateInspector(currentIdx);
    }}

    function stepFrame(delta) {{
      pausePlay();
      goToFrame(currentIdx + delta);
    }}

    function pausePlay() {{
      if (playTimer !== null) {{
        clearInterval(playTimer);
        playTimer = null;
      }}
      const btn = document.getElementById('btn-play');
      if (btn) btn.textContent = '▶ Play Gradually';
    }}

    function togglePlay() {{
      if (playTimer !== null) {{
        pausePlay();
        return;
      }}
      if (currentIdx >= FRAME_META.length - 1) {{
        goToFrame(0);
      }}
      document.getElementById('btn-play').textContent = '⏸ Pause Timeline';
      playTimer = setInterval(() => {{
        if (currentIdx >= FRAME_META.length - 1) {{
          pausePlay();
          return;
        }}
        goToFrame(currentIdx + 1);
      }}, playIntervalMs);
    }}

    function updateSpeed() {{
      playIntervalMs = parseInt(document.getElementById('speed-select').value, 10) || 2000;
      if (playTimer !== null) {{
        pausePlay();
        togglePlay();
      }}
    }}

    window.addEventListener('load', () => {{
      syncOverlayButton();
      updateInspector(currentIdx);
      applyOverlayState();
      const gd = document.getElementById('brain3d-plot');
      if (gd && gd.on) {{
        gd.on('plotly_sliderchange', (ev) => {{
          if (ev && ev.slider && typeof ev.slider.active === 'number') {{
            pausePlay();
            currentIdx = ev.slider.active;
            updateInspector(currentIdx);
            setTimeout(applyOverlayState, 40);
          }}
        }});
      }}
    }});
  </script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page_html, encoding="utf-8")
    return out_path


# =============================================================================
# 8. CLI Entrypoint
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate interactive 3D Brain Metastasis Longitudinal HTML report.")
    parser.add_argument("--input", type=Path, default=None, help="Single .npz scan path (preprocessed or _pred3d.npz).")
    parser.add_argument("--inputs", type=Path, nargs="+", default=None, help="Multiple longitudinal .npz scans in order.")
    parser.add_argument("--days", type=float, nargs="+", default=None, help="Scan days matching --inputs (e.g. 0 60 120).")
    parser.add_argument("--dates", type=str, nargs="+", default=None, help="ISO scan dates matching --inputs (e.g. 2026-01-15 2026-03-01).")
    parser.add_argument("--start-date", type=str, default="2026-01-15", help="Baseline scan date for simulated timelines.")
    parser.add_argument("--mask-source", choices=["auto", "pred", "gt"], default="auto", help="Mask channel to display.")
    parser.add_argument("--simulate-longitudinal", action="store_true", help="Simulate T0/T1/T2 progression on a single scan.")
    parser.add_argument("--horizon-days", type=float, default=60.0, help="Total growth forecast horizon in days.")
    parser.add_argument("--forecast-steps", type=int, default=4, help="Number of gradual intermediate forecast frames.")
    parser.add_argument("--no-overlay", action="store_true", help="Start with the Previous-Scan comparison ghost overlay turned OFF.")
    parser.add_argument("--overlay-opacity", type=float, default=0.34, help="Initial ghost overlay opacity (0.15 to 0.85).")
    parser.add_argument("--out", type=Path, default=Path("outputs/brain_3d_report.html"), help="Output HTML file path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.inputs:
        days = args.days if args.days and len(args.days) == len(args.inputs) else [i * 45.0 for i in range(len(args.inputs))]
        dates = args.dates if args.dates and len(args.dates) == len(args.inputs) else [_offset_date(args.start_date, d - days[0]) for d in days]
        scans = [
            load_scan_npz(p, label=f"T{i} ({dt})", day=d, scan_date=dt, mask_source=args.mask_source)
            for i, (p, d, dt) in enumerate(zip(args.inputs, days, dates))
        ]
        patient_id = args.inputs[0].stem.replace("_pred3d", "")
    elif args.input:
        base_scan = load_scan_npz(
            args.input, label=f"T0 · Baseline ({args.start_date})", day=0.0, scan_date=args.start_date, mask_source=args.mask_source
        )
        patient_id = args.input.stem.replace("_pred3d", "")
        scans = simulate_longitudinal_series(base_scan, start_date=args.start_date) if args.simulate_longitudinal else [base_scan]
    else:
        raise ValueError("Provide either --input <file.npz> or --inputs <t0.npz t1.npz ...>.")

    tracked_scans, tracking_df = track_lesions_over_time(scans, default_start_date=args.start_date)
    gradual_steps = build_gradual_forecast_steps(
        tracked_scans, horizon_days=args.horizon_days, num_steps=args.forecast_steps, default_start_date=args.start_date
    )

    overlay_on = not args.no_overlay
    fig_3d, frame_meta = build_interactive_3d_figure(
        tracked_scans,
        gradual_forecast_steps=gradual_steps,
        patient_id=patient_id,
        color_mode="status" if len(tracked_scans) > 1 else "anatomy",
        show_previous_overlay=overlay_on,
        overlay_opacity=args.overlay_opacity,
        enable_animation=(len(tracked_scans) > 1 or bool(gradual_steps)),
    )
    fig_traj = build_volume_trajectory_figure(tracking_df, gradual_steps, patient_id=patient_id)
    out_file = export_standalone_html(
        fig_3d,
        fig_traj,
        frame_meta,
        tracking_df,
        gradual_steps,
        patient_id=patient_id,
        out_path=args.out,
        is_simulated=any(s.is_simulated for s in tracked_scans),
        initial_frame_idx=len(tracked_scans) - 1,
        initial_overlay_on=overlay_on,
        initial_overlay_opacity=args.overlay_opacity,
    )
    print(f"3D interactive report generated successfully: {out_file.resolve()}")


if __name__ == "__main__":
    main()
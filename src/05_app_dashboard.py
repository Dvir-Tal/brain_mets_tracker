"""
Interactive 3D Brain Metastasis Longitudinal Tracker & Growth Forecast Dashboard.

Built on top of `src/04_brain3d_tracker.py` using Streamlit + Plotly WebGL.
Features:
    - Clean, uncluttered dark clinical UI with collapsible sidebar controls & 4 focused tabs
    - Patient-specific 1:1 3D MRI glass-brain viewer with locked camera (`uirevision`)
    - Instant scan-by-scan timeline scrubbing & gradual multi-step growth forecasting (+15d..+60d)
    - Real-time translucent Previous-Scan / Latest-MRI Comparison Ghost Overlay (ON/OFF + opacity)
    - Orthogonal 2D T1c MRI slice viewer (Axial / Coronal / Sagittal) with Jump-to-Lesion focus
    - Seamless support for Preprocessed BraTS scans, Trained Model 3D predictions (`_pred3d.npz`),
      and Uploaded Multi-Timepoint Longitudinal `.npz` scans
    - One-click export to standalone interactive 3D HTML report & CSV clinical tables

Run from project root:
    streamlit run src/05_app_dashboard.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import tempfile
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# =============================================================================
# 1. Dynamic Import of Core Engine (src/04_brain3d_tracker.py)
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINE_PATH = Path(__file__).resolve().parent / "04_brain3d_tracker.py"


def _load_tracker_engine():
    mod_name = "brain3d_tracker"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, ENGINE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate core engine at {ENGINE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


eng = _load_tracker_engine()


# =============================================================================
# 2. Page Configuration & Minimal Dark Clinical Styling
# =============================================================================

st.set_page_config(
    page_title="Brain Mets 3D Longitudinal Tracker",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 3.2rem; padding-bottom: 1.5rem; max-width: 1500px; }
      div[data-testid="stMetric"] {
        background: #0F172A; border: 1px solid #1E293B; border-radius: 10px;
        padding: 10px 14px;
      }
      div[data-testid="stMetricLabel"] { font-size: 0.78rem; color: #94A3B8; }
      div[data-testid="stMetricValue"] { font-size: 1.22rem; color: #F8FAFC; }
      .status-pill {
        display: inline-block; padding: 4px 12px; border-radius: 999px;
        font-size: 12px; font-weight: 700; letter-spacing: 0.3px;
      }
      .pill-real { background: rgba(16,185,129,0.18); color: #34D399; border: 1px solid #10B981; }
      .pill-sim  { background: rgba(245,158,11,0.18); color: #FBBF24; border: 1px solid #F59E0B; }
      .pill-pred { background: rgba(56,189,248,0.18); color: #38BDF8; border: 1px solid #38BDF8; }
      .narrative-bar {
        background: #0F172A; border-left: 3px solid #38BDF8; border-radius: 8px;
        padding: 10px 14px; font-size: 0.90rem; color: #CBD5E1; margin-bottom: 10px;
      }
      .narrative-bar.forecast { border-left-color: #FB7185; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 3. Cached Data Discovery, Pipeline Execution & Mesh Precomputation
# =============================================================================

@st.cache_data(show_spinner=False)
def load_splits_table(splits_path_str: str) -> pd.DataFrame:
    p = Path(splits_path_str)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def discover_pred3d_files(search_dir: Path) -> list[Path]:
    if not search_dir.exists():
        return []
    return sorted(search_dir.rglob("*_pred3d.npz"))


@st.cache_resource(show_spinner="Reconstructing 3D brain & computing longitudinal forecast...")
def compute_patient_bundle(
    file_paths: tuple[str, ...],
    days: tuple[float, ...],
    dates: tuple[str, ...],
    patient_id: str,
    mask_source: str,
    prob_threshold: float,
    simulate_longitudinal: bool,
    start_date: str,
    horizon_days: float,
    forecast_steps: int,
    brain_step_size: int = 3,
) -> dict[str, Any]:
    """
    Load scans, run longitudinal Hungarian tracking, build gradual multi-step forecasts,
    and precompute all 3D surface meshes ONCE per patient/configuration so frame scrubbing
    and overlay toggling are instant in Streamlit.
    """
    if len(file_paths) == 1:
        base_scan = eng.load_scan_npz(
            Path(file_paths[0]),
            label=f"T0 · Baseline ({start_date})",
            day=0.0,
            scan_date=start_date,
            mask_source=mask_source,
            prob_threshold=prob_threshold,
        )
        scans = (
            eng.simulate_longitudinal_series(base_scan, start_date=start_date)
            if simulate_longitudinal
            else [base_scan]
        )
    else:
        scans = [
            eng.load_scan_npz(
                Path(fp),
                label=f"T{i} ({dt})",
                day=d,
                scan_date=dt,
                mask_source=mask_source,
                prob_threshold=prob_threshold,
            )
            for i, (fp, d, dt) in enumerate(zip(file_paths, days, dates))
        ]

    tracked_scans, tracking_df = eng.track_lesions_over_time(scans, default_start_date=start_date)
    gradual_steps = (
        eng.build_gradual_forecast_steps(
            tracked_scans,
            horizon_days=horizon_days,
            num_steps=forecast_steps,
            default_start_date=start_date,
        )
        if horizon_days > 0
        else []
    )

    frame_meta = eng._build_frame_metadata_list(tracked_scans, gradual_steps)

    # 1. Clean 1:1 outer brain silhouette (no jagged holes or muddy blobs)
    from scipy import ndimage

    ref_scan = tracked_scans[0]
    brain_bool = np.asarray(ref_scan.brain_mask, dtype=bool)
    brain_mesh = eng.extract_surface_mesh(
        brain_bool,
        spacing_mm=ref_scan.spacing_mm,
        step_size=2,
        smooth_sigma=1.2,
    )

    # 2. Extract ONLY outer cortical sulci grooves (thin outer ribbon where T1c is dark CSF)
    if ref_scan.t1c is not None and brain_bool.any():
        t1_smooth = ndimage.gaussian_filter(ref_scan.t1c.astype(np.float32), sigma=0.8)
        outer_ribbon = brain_bool & ~ndimage.binary_erosion(brain_bool, iterations=4)
        ribbon_vals = t1_smooth[outer_ribbon]
        if ribbon_vals.size > 0:
            sulci_mask = outer_ribbon & (t1_smooth < float(np.percentile(ribbon_vals, 18)))
            coords = np.argwhere(sulci_mask)
            if coords.shape[0] > 6500:
                idx = np.linspace(0, coords.shape[0] - 1, 6500, dtype=int)
                coords = coords[idx]
            sx, sy, sz = ref_scan.spacing_mm

    if brain_mesh is not None:
        v_min = brain_mesh[0].min(axis=0) - 6.0
        v_max = brain_mesh[0].max(axis=0) + 6.0
    else:
        v_min = np.array([0.0, 0.0, 0.0])
        v_max = np.array([180.0, 180.0, 150.0])

    # Precompute lesion, edema, anatomy & GT meshes per scan
    lesion_meshes: dict[tuple[int, str], Optional[tuple[np.ndarray, np.ndarray]]] = {}
    edema_meshes: dict[int, Optional[tuple[np.ndarray, np.ndarray]]] = {}
    anatomy_meshes: dict[int, dict[str, Any]] = {}
    gt_meshes: dict[int, Optional[tuple[np.ndarray, np.ndarray]]] = {}

    for s_idx, sc in enumerate(tracked_scans):
        edema_meshes[s_idx] = eng.extract_surface_mesh(
            sc.seg_mask == 2, spacing_mm=sc.spacing_mm, step_size=2, smooth_sigma=0.8
        )
        for les in sc.lesions:
            lesion_meshes[(s_idx, les.track_id)] = eng.extract_surface_mesh(
                les.mask, spacing_mm=sc.spacing_mm, step_size=None, smooth_sigma=0.55
            )
        nec_items = [
            (
                eng.extract_surface_mesh(l.mask & (sc.seg_mask == 1), sc.spacing_mm, None, 0.55),
                eng._format_lesion_hover(l, sc.scan_date),
            )
            for l in sc.lesions
        ]
        et_items = [
            (
                eng.extract_surface_mesh(l.mask & (sc.seg_mask == 3), sc.spacing_mm, None, 0.55),
                eng._format_lesion_hover(l, sc.scan_date),
            )
            for l in sc.lesions
        ]
        anatomy_meshes[s_idx] = {
            "necrosis": eng.merge_meshes_with_hover(nec_items),
            "enhancing": eng.merge_meshes_with_hover(et_items),
        }
        if sc.gt_mask is not None:
            gt_tc = (sc.gt_mask == 1) | (sc.gt_mask == 3)
            gt_meshes[s_idx] = eng.extract_surface_mesh(
                gt_tc, spacing_mm=sc.spacing_mm, step_size=None, smooth_sigma=0.6
            )
        else:
            gt_meshes[s_idx] = None

    # Precompute gradual forecast step meshes
    forecast_meshes: dict[tuple[int, str], Optional[tuple[np.ndarray, np.ndarray]]] = {}
    last_sp = tracked_scans[-1].spacing_mm
    for step_idx, f_step in enumerate(gradual_steps):
        for r in f_step.results:
            if r.forecast_mask.any():
                forecast_meshes[(step_idx, r.track_id)] = eng.extract_surface_mesh(
                    r.forecast_mask, spacing_mm=last_sp, step_size=None, smooth_sigma=0.65
                )

    return {
        "patient_id": patient_id,
        "scans": tracked_scans,
        "tracking_df": tracking_df,
        "gradual_steps": gradual_steps,
        "frame_meta": frame_meta,
        "brain_mesh": brain_mesh,
        "bounds": (v_min, v_max),
        "lesion_meshes": lesion_meshes,
        "edema_meshes": edema_meshes,
        "anatomy_meshes": anatomy_meshes,
        "gt_meshes": gt_meshes,
        "forecast_meshes": forecast_meshes,
    }


# =============================================================================
# 4. Fast Single-Frame 3D Figure Builder (Zero Redundant Controls + uirevision)
# =============================================================================

def build_clean_dashboard_3d_figure(
    bundle: dict[str, Any],
    frame_idx: int,
    color_mode: str,
    brain_opacity: float,
    show_edema: bool,
    show_previous_overlay: bool,
    overlay_opacity: float,
    show_labels: bool,
    max_visible_labels: int = 12,
) -> go.Figure:
    """
    Assemble a crisp, single-frame 3D WebGL scene directly from precomputed meshes.
    Uses `uirevision=patient_id` so camera zoom & rotation stay locked while stepping
    across scans or toggling overlays.
    """
    scans = bundle["scans"]
    gradual_steps = bundle["gradual_steps"]
    v_min, v_max = bundle["bounds"]
    n_scans = len(scans)
    is_forecast = frame_idx >= n_scans

    scan_idx = n_scans - 1 if is_forecast else frame_idx
    scan = scans[scan_idx]
    f_step = gradual_steps[frame_idx - n_scans] if is_forecast else None

    final_f_map = {r.track_id: r for r in gradual_steps[-1].results} if gradual_steps else {}
    step_f_map = {r.track_id: r for r in f_step.results} if f_step is not None else final_f_map

    brain_trace = eng._make_mesh_trace(
        bundle["brain_mesh"], "Patient Brain (1:1 MRI)", "#94A3B8", min(brain_opacity, 0.11)
    )
    if brain_trace is not None:
        brain_trace.update(
            flatshading=False,
            lighting=dict(ambient=0.45, diffuse=0.65, specular=0.50, roughness=0.35, fresnel=0.80),
        )
    traces: list[go.BaseTraceType] = [brain_trace]

    if show_edema:
        traces.append(
            eng._make_mesh_trace(
                bundle["edema_meshes"].get(scan_idx),
                "Peritumoral Edema",
                eng.ANATOMY_COLORS["Edema"],
                0.15,
            )
        )

    # --- Mode 1: Tissue Anatomy (Necrosis vs Enhancing) ---
    if color_mode == "Tissue Anatomy" and not is_forecast:
        anat = bundle["anatomy_meshes"][scan_idx]
        m_nec = anat["necrosis"]
        m_et = anat["enhancing"]
        traces.append(
            eng._make_mesh_trace(
                None if m_nec is None else (m_nec[0], m_nec[1]),
                "Necrosis (Label 1)",
                eng.ANATOMY_COLORS["Necrosis"],
                0.90,
                hover_texts=None if m_nec is None else m_nec[2],
            )
        )
        traces.append(
            eng._make_mesh_trace(
                None if m_et is None else (m_et[0], m_et[1]),
                "Enhancing Tumor (Label 3)",
                eng.ANATOMY_COLORS["Enhancing"],
                0.86,
                hover_texts=None if m_et is None else m_et[2],
            )
        )
    # --- Mode 2: Model Prediction vs Ground Truth ---
    elif color_mode == "Prediction vs Ground Truth" and not is_forecast:
        pred_items = [
            (
                bundle["lesion_meshes"].get((scan_idx, l.track_id)),
                eng._format_lesion_hover(l, scan.scan_date, step_f_map.get(l.track_id), False),
            )
            for l in scan.lesions
        ]
        m_pred = eng.merge_meshes_with_hover(pred_items)
        traces.append(
            eng._make_mesh_trace(
                None if m_pred is None else (m_pred[0], m_pred[1]),
                "Model Prediction (Tumor Core)",
                "#10B981",
                0.65,
                hover_texts=None if m_pred is None else m_pred[2],
            )
        )
        gt_m = bundle["gt_meshes"].get(scan_idx)
        if gt_m is not None:
            traces.append(eng._make_mesh_trace(gt_m, "Ground Truth (Tumor Core)", "#38BDF8", 0.35))
    # --- Mode 3: Clinical Longitudinal Status + Ghost Overlay + Gradual Forecast ---
    else:
        has_prev = (scan_idx > 0) or is_forecast

        if is_forecast and f_step is not None:
            if show_previous_overlay:
                ghost_items = [
                    (
                        bundle["lesion_meshes"].get((scan_idx, l.track_id)),
                        eng._format_ghost_hover(
                            l,
                            scan.label,
                            scan.scan_date,
                            curr_vol_cc=step_f_map[l.track_id].predicted_volume_cc if l.track_id in step_f_map else None,
                            curr_label=f"Forecast +{int(round(f_step.horizon_days))}d",
                        ),
                    )
                    for l in scan.lesions
                ]
                m_ghost = eng.merge_meshes_with_hover(ghost_items)
                traces.append(
                    eng._make_mesh_trace(
                        None if m_ghost is None else (m_ghost[0], m_ghost[1]),
                        f"Latest Measured ({scan.scan_date})",
                        eng.GHOST_OVERLAY_COLOR,
                        overlay_opacity,
                        hover_texts=None if m_ghost is None else m_ghost[2],
                    )
                )

            f_step_idx = frame_idx - n_scans
            f_items = [
                (
                    bundle["forecast_meshes"].get((f_step_idx, r.track_id)),
                    eng._format_forecast_shell_hover(r, f_step.forecast_date),
                )
                for r in f_step.results
            ]
            m_f = eng.merge_meshes_with_hover(f_items)
            traces.append(
                eng._make_mesh_trace(
                    None if m_f is None else (m_f[0], m_f[1]),
                    f"Projected Volume (+{int(round(f_step.horizon_days))}d)",
                    "#FB7185",
                    0.50 if show_previous_overlay else 0.88,
                    hover_texts=None if m_f is None else m_f[2],
                )
            )
        else:
            active_op = 0.52 if (show_previous_overlay and has_prev) else 0.90
            for st_name in ["Baseline", "Growing", "Stable", "Shrinking", "New"]:
                st_items = [
                    (
                        bundle["lesion_meshes"].get((scan_idx, les.track_id)),
                        eng._format_lesion_hover(les, scan.scan_date, step_f_map.get(les.track_id), False),
                    )
                    for les in scan.lesions
                    if les.status == st_name
                ]
                merged = eng.merge_meshes_with_hover(st_items)
                if merged is not None:
                    traces.append(
                        eng._make_mesh_trace(
                            (merged[0], merged[1]),
                            st_name,
                            eng.STATUS_COLORS[st_name],
                            active_op,
                            hover_texts=merged[2],
                        )
                    )

            if show_previous_overlay and scan_idx > 0:
                prev_sc = scans[scan_idx - 1]
                curr_vols = {l.track_id: l.volume_cc for l in scan.lesions}
                ghost_items = [
                    (
                        bundle["lesion_meshes"].get((scan_idx - 1, p_les.track_id)),
                        eng._format_ghost_hover(
                            p_les,
                            prev_sc.label,
                            prev_sc.scan_date,
                            curr_vol_cc=curr_vols.get(p_les.track_id),
                            curr_label=scan.label,
                        ),
                    )
                    for p_les in prev_sc.lesions
                ]
                m_ghost = eng.merge_meshes_with_hover(ghost_items)
                if m_ghost is not None:
                    traces.append(
                        eng._make_mesh_trace(
                            (m_ghost[0], m_ghost[1]),
                            f"Previous Scan ({prev_sc.scan_date})",
                            eng.GHOST_OVERLAY_COLOR,
                            overlay_opacity,
                            hover_texts=m_ghost[2],
                        )
                    )

    if show_labels and scan.lesions:
        tr_key, _ = eng._make_lesion_marker_traces(
            scan.lesions, scan.scan_date, step_f_map, is_forecast, max_visible_labels=max_visible_labels
        )
        traces.append(tr_key)

    fig = go.Figure(data=traces)
    fig.update_layout(
        uirevision=bundle["patient_id"],  # Keeps exact 3D camera zoom & angle across scan steps
        hovermode="closest",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font=dict(color="#E2E8F0"),
        height=640,
        margin=dict(l=0, r=0, t=8, b=8),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.82)",
            bordercolor="#334155",
            borderwidth=1,
            font=dict(color="#F1F5F9", size=11),
            x=0.99,
            y=0.98,
            xanchor="right",
        ),
        scene=dict(
            bgcolor="#0B1120",
            aspectmode="data",
            xaxis=dict(
                title="X (mm)", range=[float(v_min[0]), float(v_max[0])],
                showbackground=False, gridcolor="#1E293B", zerolinecolor="#334155",
            ),
            yaxis=dict(
                title="Y (mm)", range=[float(v_min[1]), float(v_max[1])],
                showbackground=False, gridcolor="#1E293B", zerolinecolor="#334155",
            ),
            zaxis=dict(
                title="Z (mm)", range=[float(v_min[2]), float(v_max[2])],
                showbackground=False, gridcolor="#1E293B", zerolinecolor="#334155",
            ),
            camera=dict(eye=dict(x=1.55, y=1.35, z=0.85)),
        ),
    )
    return fig


# =============================================================================
# 5. 2D MRI Slice Renderer (Axial / Coronal / Sagittal)
# =============================================================================

def render_mri_slice_rgb(
    t1c_3d: np.ndarray,
    mask_3d: np.ndarray,
    axis: int,
    slice_idx: int,
    show_mask: bool = True,
    alpha: float = 0.45,
) -> np.ndarray:
    """Render an upright 2D T1c MRI slice with translucent BraTS segmentation overlay."""
    if axis == 0:
        img2d = t1c_3d[slice_idx, :, :]
        msk2d = mask_3d[slice_idx, :, :]
    elif axis == 1:
        img2d = t1c_3d[:, slice_idx, :]
        msk2d = mask_3d[:, slice_idx, :]
    else:
        img2d = t1c_3d[:, :, slice_idx]
        msk2d = mask_3d[:, :, slice_idx]

    img2d = np.rot90(img2d)
    msk2d = np.rot90(msk2d)

    nz = img2d[np.abs(img2d) > 1e-4]
    if nz.size > 0:
        p1, p99 = np.percentile(nz, [1, 99])
        norm = np.clip((img2d - p1) / max(p99 - p1, 1e-5), 0.0, 1.0)
    else:
        norm = np.zeros_like(img2d, dtype=np.float32)

    rgb = np.stack([norm, norm, norm], axis=-1).astype(np.float32)

    if show_mask:
        color_map = {
            2: np.array([0.98, 0.80, 0.08], dtype=np.float32),  # Edema (Yellow)
            1: np.array([0.94, 0.27, 0.27], dtype=np.float32),  # Necrosis (Red)
            3: np.array([0.06, 0.73, 0.51], dtype=np.float32),  # Enhancing (Emerald)
        }
        for lbl_val, col in color_map.items():
            sel = msk2d == lbl_val
            if np.any(sel):
                rgb[sel] = (1.0 - alpha) * rgb[sel] + alpha * col

    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


# =============================================================================
# 6. Sidebar — Data Source, Patient Selection & Clean Display Controls
# =============================================================================

with st.sidebar:
    st.markdown("## 🧠 Brain Mets Tracker")
    source_mode = st.radio(
        "Data Source",
        options=[
            "Real Longitudinal Patients (Yale)",
            "BraTS Dataset (Preprocessed)",
            "Model 3D Predictions (_pred3d.npz)",
            "Upload Longitudinal Scans (.npz)",
        ],
        index=0,
    )

    selected_files: tuple[str, ...] = ()
    selected_days: tuple[float, ...] = ()
    selected_dates: tuple[str, ...] = ()
    patient_id: str = ""
    mask_source: str = "auto"
    prob_threshold: float = 0.5
    simulate_longitudinal: bool = True
    start_date: str = "2026-01-15"

    st.divider()

    if source_mode == "Real Longitudinal Patients (Yale)":
        from datetime import datetime

        long_dir = Path(
            st.text_input(
                "Longitudinal Predictions Folder",
                value=str(PROJECT_ROOT / "data" / "longitudinal_predicted"),
            )
        )
        patient_dirs = (
            sorted(p for p in long_dir.iterdir() if p.is_dir() and list(p.glob("*.npz")))
            if long_dir.exists()
            else []
        )
        if not patient_dirs:
            st.warning(f"No predicted longitudinal patients found in `{long_dir}`.")
            st.stop()

        p_map = {f"{p.name} ({len(list(p.glob('*.npz')))} scans)": p for p in patient_dirs}
        chosen_lbl = st.selectbox("Select Longitudinal Patient", options=list(p_map.keys()))
        chosen_dir = p_map[chosen_lbl]
        npz_files = sorted(chosen_dir.glob("*.npz"))

        # Parse real scan dates from filenames (e.g. YG_08FFD4BL4BZN_2014-04-28.npz)
        dates_list, parsed_dts = [], []
        for idx, fpath in enumerate(npz_files):
            raw_date = fpath.stem.split("_")[-1]
            try:
                dt = datetime.strptime(raw_date, "%Y-%m-%d")
                dates_list.append(raw_date)
                parsed_dts.append(dt)
            except ValueError:
                dates_list.append(eng._offset_date(start_date, float(idx * 45)))
                parsed_dts.append(None)

        if all(dt is not None for dt in parsed_dts):
            t0 = parsed_dts[0]
            days_list = [float((dt - t0).days) for dt in parsed_dts]
            st.caption(f"Timeline: **{dates_list[0]}** → **{dates_list[-1]}** ({int(days_list[-1])} days)")
        else:
            days_list = [float(i * 45) for i in range(len(npz_files))]

        patient_id = chosen_dir.name
        selected_files = tuple(str(p) for p in npz_files)
        selected_days = tuple(days_list)
        selected_dates = tuple(dates_list)
        start_date = dates_list[0]
        mask_source = "auto"
        simulate_longitudinal = False

    elif source_mode == "BraTS Dataset (Preprocessed)":
        data_root = PROJECT_ROOT / "data" / "processed_kaggle"
        splits_df = load_splits_table(str(data_root / "splits.csv"))

        if splits_df.empty:
            st.error(f"Could not find `splits.csv` under `{data_root}`.")
            st.stop()

        split_choice = st.selectbox("Dataset Split", options=["val", "train", "test", "All"], index=0)
        sub_df = splits_df if split_choice == "All" else splits_df[splits_df["split"] == split_choice]

        lesion_filter = st.selectbox(
            "Lesion Count Filter",
            options=["Clean Multi-Lesion (2–8)", "Single Lesion (1)", "High Burden (9+)", "All Patients"],
            index=0,
        )
        if lesion_filter == "Clean Multi-Lesion (2–8)":
            cand = sub_df[sub_df["core_lesions"].between(2, 8)]
        elif lesion_filter == "Single Lesion (1)":
            cand = sub_df[sub_df["core_lesions"] == 1]
        elif lesion_filter == "High Burden (9+)":
            cand = sub_df[sub_df["core_lesions"] >= 9]
        else:
            cand = sub_df

        if cand.empty:
            cand = sub_df

        cand = cand.sort_values("core_lesions", ascending=False).reset_index(drop=True)
        vol_col = next((c for c in cand.columns if "vol" in c.lower()), None)
        options_map = {
            (
                f"{row['patient_id']}  ({int(row['core_lesions'])} lesions | {float(row[vol_col]):.2f} cc)"
                if vol_col is not None and pd.notna(row[vol_col])
                else f"{row['patient_id']}  ({int(row['core_lesions'])} lesions)"
            ): row
            for _, row in cand.iterrows()
        }
        choice_lbl = st.selectbox("Select Patient", options=list(options_map.keys()))
        row = options_map[choice_lbl]
        patient_id = str(row["patient_id"])
        selected_files = (str(data_root / row["npz_file"]),)
        simulate_longitudinal = st.toggle("Simulate Follow-Up Timeline (T0–T2)", value=True)

    elif source_mode == "Model 3D Predictions (_pred3d.npz)":
        pred_dir_str = st.text_input(
            "Predictions Folder",
            value=str(PROJECT_ROOT / "outputs"),
            help="Point to any folder containing *_pred3d.npz files exported from Colab/Kaggle training.",
        )
        pred_files = discover_pred3d_files(Path(pred_dir_str))
        if not pred_files:
            st.info(
                "No `*_pred3d.npz` files found yet. Once training finishes in Colab/Kaggle, "
                "download `val_pred_volumes_3d/` into `outputs/` and refresh."
            )
            st.stop()

        pred_map = {p.stem.replace("_pred3d", ""): p for p in pred_files}
        patient_id = st.selectbox("Select Predicted Patient", options=list(pred_map.keys()))
        selected_files = (str(pred_map[patient_id]),)
        mask_source = st.radio(
            "Active Mask",
            options=["pred", "gt"],
            format_func=lambda x: "Model Prediction" if x == "pred" else "Ground Truth",
            horizontal=True,
        )
        if mask_source == "pred":
            prob_threshold = st.slider("Probability Threshold", min_value=0.15, max_value=0.85, value=0.50, step=0.05)
        simulate_longitudinal = st.toggle("Simulate Follow-Up Timeline (T0–T2)", value=True)

    else:
        st.caption("Upload 1 or more `.npz` scans (ordered from earliest to latest) for real longitudinal tracking.")
        uploads = st.file_uploader("Upload Scan(s)", type=["npz"], accept_multiple_files=True)
        if not uploads:
            st.info("Upload at least one `.npz` file to begin.")
            st.stop()

        tmp_dir = Path(tempfile.gettempdir()) / "brain_mets_dashboard_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        saved_paths, days_list, dates_list = [], [], []
        for idx, up in enumerate(uploads):
            dest = tmp_dir / up.name
            dest.write_bytes(up.getvalue())
            saved_paths.append(str(dest))
            d_val = st.number_input(
                f"Day for {up.name}", min_value=0, max_value=3650, value=idx * 45, step=15, key=f"day_{idx}"
            )
            days_list.append(float(d_val))
            dates_list.append(eng._offset_date(start_date, float(d_val)))

        patient_id = Path(uploads[0].name).stem.replace("_pred3d", "")
        selected_files = tuple(saved_paths)
        selected_days = tuple(days_list)
        selected_dates = tuple(dates_list)
        simulate_longitudinal = len(saved_paths) == 1 and st.toggle("Simulate Follow-Up Timeline", value=False)

    st.divider()
    st.markdown("### ⏱ Forecast & 3D Display")
    horizon_days = st.slider("Forecast Horizon (Days)", min_value=0, max_value=120, value=60, step=15)
    forecast_steps = (
        st.slider("Gradual Forecast Steps", min_value=1, max_value=6, value=4, step=1) if horizon_days > 0 else 0
    )

    color_options = ["Clinical Status", "Tissue Anatomy"]
    if source_mode == "Model 3D Predictions (_pred3d.npz)":
        color_options.append("Prediction vs Ground Truth")
    color_mode = st.selectbox("3D Color Mode", options=color_options, index=0)

    show_previous_overlay = st.toggle("Compare Previous Scan (Ghost)", value=True)
    overlay_opacity = st.slider("Ghost Opacity", 0.15, 0.80, 0.34, 0.05, disabled=not show_previous_overlay)
    brain_opacity = st.slider("Brain Shell Opacity", 0.04, 0.35, 0.12, 0.02)
    show_edema = st.toggle("Show Peritumoral Edema", value=False)
    show_labels = st.toggle("Show 3D Lesion IDs", value=False)


# =============================================================================
# 7. Run Core Pipeline (Cached)
# =============================================================================

bundle = compute_patient_bundle(
    file_paths=selected_files,
    days=selected_days,
    dates=selected_dates,
    patient_id=patient_id,
    mask_source=mask_source,
    prob_threshold=prob_threshold,
    simulate_longitudinal=simulate_longitudinal,
    start_date=start_date,
    horizon_days=float(horizon_days),
    forecast_steps=int(forecast_steps),
)

scans = bundle["scans"]
tracking_df: pd.DataFrame = bundle["tracking_df"]
gradual_steps = bundle["gradual_steps"]
frame_meta: list[dict] = bundle["frame_meta"]


# =============================================================================
# 8. Compact Header + Collapsible Guide (Zero Viewport Clutter)
# =============================================================================

h_col1, h_col2 = st.columns([4, 1.5])
with h_col1:
    st.markdown(f"### 🧠 3D Brain Metastasis Longitudinal Tracker — `{patient_id}`")
with h_col2:
    if any(s.is_simulated for s in scans):
        st.markdown(
            '<div style="text-align:right;margin-top:8px;"><span class="status-pill pill-sim">SIMULATED DEMO (1:1 T0 MRI)</span></div>',
            unsafe_allow_html=True,
        )
    elif source_mode == "Model 3D Predictions (_pred3d.npz)":
        st.markdown(
            '<div style="text-align:right;margin-top:8px;"><span class="status-pill pill-pred">3D MODEL PREDICTION</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="text-align:right;margin-top:8px;"><span class="status-pill pill-real">CLINICAL LONGITUDINAL MRI</span></div>',
            unsafe_allow_html=True,
        )

with st.expander("ℹ️ Guide: 1:1 Patient-Specific Brain, Comparison Overlay & Clinical Color Criteria", expanded=False):
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(
            """
            **How to Use This Dashboard**
            - **1:1 Patient-Specific Anatomy:** The translucent brain shell is extracted directly from this patient's own MRI volume in millimeter coordinates (not a generic template).
            - **Simultaneous Ghost Overlay:** Enable **Compare Previous Scan** in the sidebar to inspect the prior scan (or latest MRI during Forecast) in translucent cyan *at the exact same time* as the active scan — camera zoom stays locked as you step through time.
            - **Direct Lesion Inspection:** Hover directly over any colored 3D tumor surface or cyan ghost shell for exact volume (cc), equivalent diameter (mm), % change, doubling time (VDT), and forecast range.
            """
        )
    with g2:
        st.markdown(
            """
            **Clinical Color Legend**
            - 🔵 **Baseline:** Initial T0 scan reference
            - 🔴 **Growing:** Volume increase ≥ +25% vs previous scan
            - 🟡 **Stable:** Volume within ±25%
            - 🟢 **Shrinking:** Volume decrease ≤ −25%
            - 🟣 **New:** Newly emerged metastasis
            - 🩵 **Cyan Ghost:** Previous scan (or latest measured MRI during Forecast)
            - 🩷 **Pink Shell:** Gradual projected future volume
            """
        )


# =============================================================================
# 9. Four Focused Tabs
# =============================================================================

tab_3d, tab_2d, tab_traj, tab_tables = st.tabs([
    "🧠 3D Brain & Timeline",
    "🔬 2D MRI Slices",
    "📈 Volume & Growth Forecast",
    "📋 Clinical Tables & Export",
])


# -----------------------------------------------------------------------------
# TAB 1: Clean 3D Brain & Scan-by-Scan Timeline
# -----------------------------------------------------------------------------
with tab_3d:
    n_frames = len(frame_meta)
    frame_labels = [m["short_label"] for m in frame_meta]
    slider_key = f"timeline_slider_{patient_id}_{n_frames}"
    default_idx = min(len(scans) - 1, max(0, n_frames - 1))

    if slider_key not in st.session_state or st.session_state[slider_key] not in frame_labels:
        st.session_state[slider_key] = frame_labels[default_idx]

    def _step_timeline(delta: int) -> None:
        cur = frame_labels.index(st.session_state[slider_key])
        st.session_state[slider_key] = frame_labels[(cur + delta) % n_frames]

    if n_frames > 1:
        nav1, nav2, nav3 = st.columns([0.9, 6.2, 0.9], vertical_alignment="center")
        with nav1:
            st.button("⏮ Prev", on_click=_step_timeline, args=(-1,), use_container_width=True)
        with nav2:
            st.select_slider(
                "Timeline Scan / Gradual Forecast Stage",
                options=frame_labels,
                key=slider_key,
                label_visibility="collapsed",
            )
        with nav3:
            st.button("Next ⏭", on_click=_step_timeline, args=(1,), use_container_width=True)

    active_idx = frame_labels.index(st.session_state[slider_key])
    m_cur = frame_meta[active_idx]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Scan Date", m_cur["scan_date"], f"Day {m_cur['day']}")
    k2.metric("Active Lesions", str(m_cur["lesion_count"]), f"{m_cur['counts']['Growing']} ↑  /  {m_cur['counts']['Shrinking']} ↓")
    k3.metric("Total Burden", f"{m_cur['total_vol_cc']:.3f} cc", m_cur["pct_vs_base"])
    k4.metric("Stage", "Gradual Forecast" if m_cur["is_forecast"] else ("Baseline" if active_idx == 0 else "Follow-Up"))
    ghost_txt = (
        m_cur["overlay_ref"]
        if (show_previous_overlay and m_cur["has_overlay"])
        else ("Hidden (OFF)" if m_cur["has_overlay"] else "None (T0)")
    )
    k5.metric("Ghost Reference", ghost_txt.split(" (")[0])

    bar_cls = "narrative-bar forecast" if m_cur["is_forecast"] else "narrative-bar"
    st.markdown(f'<div class="{bar_cls}">{m_cur["narrative"]}</div>', unsafe_allow_html=True)

    fig_3d = build_clean_dashboard_3d_figure(
        bundle=bundle,
        frame_idx=active_idx,
        color_mode=color_mode,
        brain_opacity=brain_opacity,
        show_edema=show_edema,
        show_previous_overlay=show_previous_overlay,
        overlay_opacity=overlay_opacity,
        show_labels=show_labels,
    )
    st.plotly_chart(fig_3d, use_container_width=True, config={"displaylogo": False})


# -----------------------------------------------------------------------------
# TAB 2: Orthogonal 2D MRI Slices (Axial / Coronal / Sagittal)
# -----------------------------------------------------------------------------
with tab_2d:
    scan_options = {s.label: idx for idx, s in enumerate(scans)}
    c_sel, c_jump, c_alpha, c_toggle = st.columns([2.2, 2.2, 1.5, 1.2], vertical_alignment="bottom")
    with c_sel:
        s2d_lbl = st.selectbox("Scan for 2D MRI Inspection", options=list(scan_options.keys()), index=len(scans) - 1)
    s2d = scans[scan_options[s2d_lbl]]

    if s2d.t1c is None:
        st.warning("This `.npz` file does not include a `t1c` MRI intensity volume.")
    else:
        shape = s2d.t1c.shape
        default_coords = (shape[0] // 2, shape[1] // 2, shape[2] // 2)
        with c_jump:
            les_choices = ["Volume Center"] + [
                f"{l.track_id} ({l.status} · {l.volume_cc:.3f} cc)" for l in s2d.lesions
            ]
            jump_pick = st.selectbox("Jump Slices to Lesion", options=les_choices, index=1 if s2d.lesions else 0)
            if jump_pick != "Volume Center":
                tid_pick = jump_pick.split(" ")[0]
                match_l = next((l for l in s2d.lesions if l.track_id == tid_pick), None)
                if match_l is not None:
                    default_coords = tuple(int(round(c)) for c in match_l.centroid_vox)
        with c_alpha:
            mask_alpha = st.slider("Overlay Opacity", 0.10, 0.85, 0.45, 0.05)
        with c_toggle:
            show_2d_mask = st.toggle("Show Mask", value=True)

        st.caption("Overlay Colors: 🟢 Enhancing Tumor (Label 3) · 🔴 Necrosis (Label 1) · 🟡 Edema (Label 2)")

        col_ax, col_cor, col_sag = st.columns(3)
        with col_ax:
            z_idx = st.slider("Axial (Z)", 0, shape[2] - 1, int(np.clip(default_coords[2], 0, shape[2] - 1)), key=f"z_{patient_id}_{jump_pick}")
            st.image(render_mri_slice_rgb(s2d.t1c, s2d.seg_mask, axis=2, slice_idx=z_idx, show_mask=show_2d_mask, alpha=mask_alpha), use_container_width=True)
        with col_cor:
            y_idx = st.slider("Coronal (Y)", 0, shape[1] - 1, int(np.clip(default_coords[1], 0, shape[1] - 1)), key=f"y_{patient_id}_{jump_pick}")
            st.image(render_mri_slice_rgb(s2d.t1c, s2d.seg_mask, axis=1, slice_idx=y_idx, show_mask=show_2d_mask, alpha=mask_alpha), use_container_width=True)
        with col_sag:
            x_idx = st.slider("Sagittal (X)", 0, shape[0] - 1, int(np.clip(default_coords[0], 0, shape[0] - 1)), key=f"x_{patient_id}_{jump_pick}")
            st.image(render_mri_slice_rgb(s2d.t1c, s2d.seg_mask, axis=0, slice_idx=x_idx, show_mask=show_2d_mask, alpha=mask_alpha), use_container_width=True)

        if s2d.gt_mask is not None and source_mode == "Model 3D Predictions (_pred3d.npz)":
            st.divider()
            st.markdown("#### Ground Truth vs Model Prediction (Axial Slice Comparison)")
            cmp1, cmp2 = st.columns(2)
            with cmp1:
                st.caption("Ground Truth Annotation")
                st.image(render_mri_slice_rgb(s2d.t1c, s2d.gt_mask, axis=2, slice_idx=z_idx, show_mask=True, alpha=mask_alpha), use_container_width=True)
            with cmp2:
                st.caption(f"Model Prediction (Threshold = {prob_threshold:.2f})")
                st.image(render_mri_slice_rgb(s2d.t1c, s2d.seg_mask, axis=2, slice_idx=z_idx, show_mask=True, alpha=mask_alpha), use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 3: Volume Progression & Gradual Growth Forecast
# -----------------------------------------------------------------------------
with tab_traj:
    if tracking_df.empty:
        st.info("No lesions detected above the minimum voxel threshold.")
    else:
        max_lines = st.slider("Top Lesions Displayed on Chart", min_value=3, max_value=20, value=8, step=1)
        fig_traj = eng.build_volume_trajectory_figure(
            tracking_df, gradual_steps, patient_id=patient_id, max_individual_lines=max_lines
        )
        st.plotly_chart(fig_traj, use_container_width=True, config={"displaylogo": False})

        if gradual_steps:
            st.markdown("#### Lesion Spotlight")
            final_res = gradual_steps[-1].results
            if final_res:
                spot_id = st.selectbox("Inspect Individual Metastasis", options=[r.track_id for r in final_res])
                fr = next(r for r in final_res if r.track_id == spot_id)
                delta_f = 100.0 * (fr.predicted_volume_cc - fr.last_volume_cc) / max(fr.last_volume_cc, 1e-6)
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Latest Measured", f"{fr.last_volume_cc:.3f} cc", f"Day {int(round(fr.last_day))}")
                s2.metric(f"Projected (Day {int(round(fr.forecast_day))})", f"{fr.predicted_volume_cc:.3f} cc", f"{delta_f:+.1f}%")
                s3.metric("95% Forecast Range", f"{fr.lower_volume_cc:.3f} – {fr.upper_volume_cc:.3f} cc")
                s4.metric("Est. Doubling Time (VDT)", "Not growing" if fr.vdt_days is None else f"{fr.vdt_days:.1f} days", fr.trend_label)


# -----------------------------------------------------------------------------
# TAB 4: Clinical Tables, CSV & Standalone 3D HTML Export
# -----------------------------------------------------------------------------
with tab_tables:
    ex1, ex2 = st.columns([2, 1], vertical_alignment="center")
    with ex1:
        st.markdown("#### Export Portable Standalone 3D HTML Report")
        st.caption(
            "Generates a self-contained HTML file with interactive 3D brain, timeline playback, "
            "Compare Overlay toggle, volume forecast chart, and clinical tables — shareable in any browser."
        )
    with ex2:
        if st.button("📦 Build Standalone HTML Report", type="primary", use_container_width=True):
            with st.spinner("Generating standalone 3D HTML report..."):
                full_fig_3d, full_meta = eng.build_interactive_3d_figure(
                    scans,
                    gradual_forecast_steps=gradual_steps,
                    patient_id=patient_id,
                    color_mode="status" if len(scans) > 1 else "anatomy",
                    brain_opacity=brain_opacity,
                    show_edema=show_edema,
                    show_previous_overlay=show_previous_overlay,
                    overlay_opacity=overlay_opacity,
                    enable_animation=(len(scans) > 1 or bool(gradual_steps)),
                )
                full_fig_traj = eng.build_volume_trajectory_figure(tracking_df, gradual_steps, patient_id=patient_id)
                out_html_path = PROJECT_ROOT / "outputs" / f"{patient_id}_3d_report.html"
                eng.export_standalone_html(
                    full_fig_3d,
                    full_fig_traj,
                    full_meta,
                    tracking_df,
                    gradual_steps,
                    patient_id=patient_id,
                    out_path=out_html_path,
                    is_simulated=any(s.is_simulated for s in scans),
                    initial_frame_idx=len(scans) - 1,
                    initial_overlay_on=show_previous_overlay,
                    initial_overlay_opacity=overlay_opacity,
                )
                st.session_state["last_html_bytes"] = out_html_path.read_bytes()
                st.session_state["last_html_name"] = out_html_path.name
                st.success(f"Saved to `{out_html_path.relative_to(PROJECT_ROOT)}`")

        if "last_html_bytes" in st.session_state:
            st.download_button(
                label=f"⬇️ Download {st.session_state['last_html_name']}",
                data=st.session_state["last_html_bytes"],
                file_name=st.session_state["last_html_name"],
                mime="text/html",
                use_container_width=True,
            )

    st.divider()

    if gradual_steps:
        f_step_last = gradual_steps[-1]
        st.markdown(f"#### Projected Burden Summary — Target {f_step_last.forecast_date} (Day {int(round(f_step_last.forecast_day))})")
        f_df = pd.DataFrame([
            {
                "Lesion ID": f.track_id,
                "Latest Vol (cc)": round(f.last_volume_cc, 4),
                "Projected Vol (cc)": round(f.predicted_volume_cc, 4),
                "Projected Change (%)": round(100.0 * (f.predicted_volume_cc - f.last_volume_cc) / max(f.last_volume_cc, 1e-6), 1),
                "Lower 95% (cc)": round(f.lower_volume_cc, 4),
                "Upper 95% (cc)": round(f.upper_volume_cc, 4),
                "Est. VDT (days)": None if f.vdt_days is None else round(f.vdt_days, 1),
                "Projection": f.trend_label,
            }
            for f in f_step_last.results
        ])
        st.dataframe(f_df, use_container_width=True, hide_index=True)

    st.markdown("#### Full Longitudinal Measurements")
    if not tracking_df.empty:
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st_filter = st.multiselect(
                "Filter by Status",
                options=sorted(tracking_df["status"].unique()),
                default=sorted(tracking_df["status"].unique()),
            )
        with f_col2:
            id_filter = st.multiselect(
                "Filter by Lesion ID (empty = all)",
                options=sorted(tracking_df["track_id"].unique()),
                default=[],
            )

        filt_df = tracking_df[tracking_df["status"].isin(st_filter)]
        if id_filter:
            filt_df = filt_df[filt_df["track_id"].isin(id_filter)]

        st.dataframe(filt_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Measurements CSV",
            data=filt_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{patient_id}_longitudinal_metrics.csv",
            mime="text/csv",
        )
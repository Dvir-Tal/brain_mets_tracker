from pathlib import Path
import random
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import label as cc_label
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

# --- Project Configuration (Spec) ---
PROJECT_ROOT = Path(r"C:\Projects\brain_mets_tracker")
DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pretreat_masks"
    / "PKG - Pretreat-MetsToBrain-Masks"
    / "Pretreat-MetsToBrain-Masks"
)
SUMMARY_CSV = PROJECT_ROOT / "data" / "dataset_summary.csv"
AUDIT_CSV = PROJECT_ROOT / "data" / "deep_audit_sample.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "eda"

REQUIRED_SUFFIXES = ["t1n", "t1c", "t2w", "t2f", "seg"]
MRI_SUFFIXES = ["t1n", "t1c", "t2w", "t2f"]

FULL_AUDIT_SAMPLE_SIZE = 20   # Number of random patients for full MRI content audit
RANDOM_SEED = 42              # Fixed seed for reproducibility
MIN_LESION_VOXELS = 5         # ~0.005 cc (~2.1 mm diameter) to filter single-voxel noise


def find_modality(patient_dir: Path, suffix: str) -> Path | None:
    """Locate a NIfTI file matching the given modality suffix inside a patient directory."""
    return next(patient_dir.glob(f"*-{suffix}.nii*"), None)


def analyze_components(binary_mask: np.ndarray, voxel_cc: float, min_voxels: int) -> dict:
    """Compute raw and size-filtered 3D connected component statistics for a binary mask."""
    structure_3d = np.ones((3, 3, 3), dtype=int)  # 26-connectivity in 3D
    labeled, raw_count = cc_label(binary_mask, structure=structure_3d)
    if raw_count == 0:
        return {
            "raw_count": 0,
            "filtered_count": 0,
            "tiny_specks_count": 0,
            "min_cc": np.nan,
            "max_cc": np.nan,
        }

    # Count voxels per component in a single vectorized pass
    counts = np.bincount(labeled.ravel())[1:]
    filtered_counts = counts[counts >= min_voxels]
    tiny_specks = int(np.sum(counts < min_voxels))

    return {
        "raw_count": int(raw_count),
        "filtered_count": int(len(filtered_counts)),
        "tiny_specks_count": tiny_specks,
        "min_cc": round(float(filtered_counts.min()) * voxel_cc, 4) if filtered_counts.size else np.nan,
        "max_cc": round(float(filtered_counts.max()) * voxel_cc, 4) if filtered_counts.size else np.nan,
    }


def deep_audit_patient(patient_id: str, files: dict[str, Path]) -> list[dict]:
    """Load all 4 MRI sequences for a patient to check for NaNs, Infs, empty volumes, and intensity ranges."""
    records = []
    for mod in MRI_SUFFIXES:
        img = nib.load(files[mod])
        data = img.get_fdata(dtype=np.float32)

        has_nan = bool(np.isnan(data).any())
        has_inf = bool(np.isinf(data).any())
        nz = data[data > 0]
        is_empty = nz.size == 0

        records.append({
            "patient_id": patient_id,
            "modality": mod,
            "has_nan": has_nan,
            "has_inf": has_inf,
            "is_empty": is_empty,
            "nonzero_pct": round(100.0 * nz.size / data.size, 2),
            "min_val": round(float(np.nanmin(data)), 2),
            "p99_val": round(float(np.percentile(nz, 99)), 2) if not is_empty else 0.0,
            "max_val": round(float(np.nanmax(data)), 2),
        })
    return records


def run_eda() -> tuple[pd.DataFrame, dict[str, Path]]:
    """Audit dataset integrity, compute lesion statistics, and export summary CSVs."""
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_ROOT}")

    patient_dirs = sorted([p for p in DATA_ROOT.iterdir() if p.is_dir()])
    patient_map = {p.name: p for p in patient_dirs}

    rng = random.Random(RANDOM_SEED)
    sample_size = min(FULL_AUDIT_SAMPLE_SIZE, len(patient_dirs))
    deep_audit_ids = set(rng.sample([p.name for p in patient_dirs], k=sample_size))

    print(f"Found {len(patient_dirs)} patient directories.")
    print(f"Running fast header/mask audit on all patients + full MRI content audit on {sample_size} random patients...")

    summary_rows = []
    deep_audit_rows = []
    missing_files = []
    header_mismatches = []
    all_labels = set()
    all_shapes = set()
    all_zooms = set()
    non_integer_masks = []

    for pdir in patient_dirs:
        files = {s: find_modality(pdir, s) for s in REQUIRED_SUFFIXES}
        missing = [s for s, f in files.items() if f is None]
        if missing:
            missing_files.append((pdir.name, missing))
            continue

        # Fast header verification across all 5 files (avoids loading MRI voxel arrays)
        seg_img = nib.load(files["seg"])
        seg_shape = seg_img.shape
        seg_zooms = tuple(round(float(z), 2) for z in seg_img.header.get_zooms()[:3])

        for mod in MRI_SUFFIXES:
            m_img = nib.load(files[mod])
            m_zooms = tuple(round(float(z), 2) for z in m_img.header.get_zooms()[:3])
            if m_img.shape != seg_shape or m_zooms != seg_zooms:
                header_mismatches.append((pdir.name, mod, m_img.shape, m_zooms, seg_shape, seg_zooms))

        # Full voxel-level MRI audit for the sampled subset
        if pdir.name in deep_audit_ids:
            deep_audit_rows.extend(deep_audit_patient(pdir.name, files))

        # Segmentation mask analysis for all patients
        raw_seg = seg_img.get_fdata()
        if not np.allclose(raw_seg, np.rint(raw_seg), atol=1e-4):
            non_integer_masks.append(pdir.name)

        seg = np.rint(raw_seg).astype(np.uint8)
        voxel_cc = float(np.prod(seg_img.header.get_zooms()[:3])) / 1000.0

        all_labels.update(np.unique(seg).tolist())
        all_shapes.add(seg_shape)
        all_zooms.add(seg_zooms)

        nec_mask = seg == 1
        edema_mask = seg == 2
        enh_mask = (seg == 3) | (seg == 4)
        core_mask = nec_mask | enh_mask
        whole_mask = seg > 0

        core_stats = analyze_components(core_mask, voxel_cc, MIN_LESION_VOXELS)
        whole_stats = analyze_components(whole_mask, voxel_cc, MIN_LESION_VOXELS)

        summary_rows.append({
            "patient_id": pdir.name,
            "deep_audited": pdir.name in deep_audit_ids,
            "shape": str(seg_shape),
            "voxel_mm": str(seg_zooms),
            # Primary metric: Tumor Core (Necrosis + Enhancing)
            "core_lesions": core_stats["filtered_count"],
            "core_lesions_raw": core_stats["raw_count"],
            "core_tiny_specks": core_stats["tiny_specks_count"],
            "min_core_lesion_cc": core_stats["min_cc"],
            "max_core_lesion_cc": core_stats["max_cc"],
            "core_total_cc": round(float(np.sum(core_mask)) * voxel_cc, 3),
            # Secondary metric: Whole Tumor (Core + Edema)
            "whole_lesions": whole_stats["filtered_count"],
            "whole_lesions_raw": whole_stats["raw_count"],
            "whole_total_cc": round(float(np.sum(whole_mask)) * voxel_cc, 3),
            # Subregion volume breakdown
            "necrosis_cc": round(float(np.sum(nec_mask)) * voxel_cc, 3),
            "edema_cc": round(float(np.sum(edema_mask)) * voxel_cc, 3),
            "enhancing_cc": round(float(np.sum(enh_mask)) * voxel_cc, 3),
        })

    df = pd.DataFrame(summary_rows)
    df.to_csv(SUMMARY_CSV, index=False)

    audit_df = pd.DataFrame(deep_audit_rows)
    audit_df.to_csv(AUDIT_CSV, index=False)

    # --- Print Engineering Audit Report ---
    print("\n================ DATASET QUALITY AUDIT (EDA) ================")
    print(f"Valid patients: {len(df)} | Missing files: {len(missing_files)} | Header mismatches: {len(header_mismatches)}")
    if missing_files:
        print("  Sample missing files:", missing_files[:5])
    if header_mismatches:
        print("  Sample header mismatches:", header_mismatches[:5])
    if non_integer_masks:
        print(f"  WARNING: Non-integer mask values detected in {len(non_integer_masks)} patients.")

    print(f"Unique mask labels: {sorted(all_labels)}")
    print(f"Volume shapes: {all_shapes}")
    print(f"Voxel spacings (mm): {all_zooms}")

    bad_audit = audit_df[audit_df["has_nan"] | audit_df["has_inf"] | audit_df["is_empty"]]
    print(f"\nDeep MRI Content Audit ({sample_size} patients / {len(audit_df)} scans):")
    print(f"  Scans with NaN / Inf / Empty: {len(bad_audit)}")
    if not bad_audit.empty:
        print(bad_audit[["patient_id", "modality", "has_nan", "has_inf", "is_empty"]])

    print(f"\nLesion Statistics (Primary: Tumor Core, min size >= {MIN_LESION_VOXELS} voxels):")
    print(f"  Core lesions per patient  — Median: {df['core_lesions'].median():.1f} | Mean: {df['core_lesions'].mean():.2f} | Max: {df['core_lesions'].max()}")
    print(f"  Whole regions per patient — Median: {df['whole_lesions'].median():.1f} | Max: {df['whole_lesions'].max()}")
    print(f"  Tiny specks (< {MIN_LESION_VOXELS} voxels) in Core across dataset: {df['core_tiny_specks'].sum()} (in {(df['core_tiny_specks'] > 0).sum()} patients)")
    print(f"  Patients with zero core lesions (edema-only or empty): {(df['core_lesions'] == 0).sum()}")

    valid_core = df.dropna(subset=["min_core_lesion_cc"])
    small_cases = (valid_core["min_core_lesion_cc"] < 0.1).sum()
    print(f"  Total core volume per patient (cc) — Median: {df['core_total_cc'].median():.2f} | Range: [{df['core_total_cc'].min():.3f}, {df['core_total_cc'].max():.2f}]")
    print(f"  Patients with tiny metastasis (< 0.1 cc): {small_cases} ({100 * small_cases / len(df):.1f}%)")
    print(f"\nSaved audit tables:\n  - {SUMMARY_CSV}\n  - {AUDIT_CSV}")

    return df, patient_map


def norm_for_display(slice_2d: np.ndarray) -> np.ndarray:
    """Percentile-based contrast normalization on non-zero brain voxels for visualization."""
    nz = slice_2d[slice_2d > 0]
    if nz.size == 0:
        return slice_2d
    lo, hi = np.percentile(nz, [1, 99.5])
    return np.clip((slice_2d - lo) / max(hi - lo, 1e-6), 0, 1)


def make_mask_rgba(mask_2d: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Convert integer segmentation slice to an RGBA overlay with transparent background."""
    rgba = np.zeros((*mask_2d.shape, 4), dtype=np.float32)
    rgba[mask_2d == 1] = [1.0, 0.2, 0.2, alpha]                     # Necrosis (Red)
    rgba[mask_2d == 2] = [1.0, 0.85, 0.0, alpha * 0.65]             # Edema (Yellow)
    rgba[(mask_2d == 3) | (mask_2d == 4)] = [0.0, 0.9, 0.45, alpha] # Enhancing Tumor (Green)
    return rgba


def render_patient_figure(
    patient_dir: Path,
    case_label: str,
    focus_mode: str = "max_core",
    save_path: Path | None = None,
    show: bool = False,
) -> None:
    """Render all 4 MRI sequences plus T1c/FLAIR mask overlays for a selected axial slice."""
    vols = {}
    for s in REQUIRED_SUFFIXES:
        img = nib.as_closest_canonical(nib.load(find_modality(patient_dir, s)))
        vols[s] = img.get_fdata()

    seg = np.rint(vols["seg"]).astype(np.uint8)
    core = (seg == 1) | (seg == 3) | (seg == 4)

    bbox_rot = None
    if focus_mode == "smallest_lesion":
        labeled, _ = cc_label(core, structure=np.ones((3, 3, 3), dtype=int))
        counts = np.bincount(labeled.ravel())[1:]
        valid_ids = [i + 1 for i, c in enumerate(counts) if c >= MIN_LESION_VOXELS]
        if valid_ids:
            smallest_id = min(valid_ids, key=lambda idx: counts[idx - 1])
            target_mask = labeled == smallest_id
            z_scores = target_mask.sum(axis=(0, 1))
            best_z = int(np.argmax(z_scores))
            # Compute bounding box around the tiny lesion in rotated display coordinates
            rot_target = np.rot90(target_mask[:, :, best_z])
            ys, xs = np.where(rot_target)
            if ys.size > 0:
                pad = 8
                bbox_rot = (
                    xs.min() - pad,
                    ys.min() - pad,
                    (xs.max() - xs.min()) + 2 * pad,
                    (ys.max() - ys.min()) + 2 * pad,
                )
        else:
            best_z = int(np.argmax((seg > 0).sum(axis=(0, 1))))
    else:
        z_scores = core.sum(axis=(0, 1))
        if z_scores.max() == 0:
            z_scores = (seg > 0).sum(axis=(0, 1))
        best_z = int(np.argmax(z_scores))

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle(f"{case_label} | {patient_dir.name} | Slice z={best_z}/{seg.shape[2]}", fontsize=12, fontweight="bold")

    t1n_s = np.rot90(norm_for_display(vols["t1n"][:, :, best_z]))
    t1c_s = np.rot90(norm_for_display(vols["t1c"][:, :, best_z]))
    t2w_s = np.rot90(norm_for_display(vols["t2w"][:, :, best_z]))
    t2f_s = np.rot90(norm_for_display(vols["t2f"][:, :, best_z]))
    seg_s = np.rot90(seg[:, :, best_z])
    overlay = make_mask_rgba(seg_s)

    panels = [
        (axes[0, 0], t1n_s, None, "T1 Pre-contrast (t1n)"),
        (axes[0, 1], t1c_s, None, "T1 Post-contrast (t1c)"),
        (axes[0, 2], t2w_s, None, "T2-weighted (t2w)"),
        (axes[1, 0], t2f_s, None, "T2-FLAIR (t2f)"),
        (axes[1, 1], t1c_s, overlay, "T1c + Mask"),
        (axes[1, 2], t2f_s, overlay, "FLAIR + Mask"),
    ]

    for ax, base, mask_rgba, title in panels:
        ax.imshow(base, cmap="gray")
        if mask_rgba is not None:
            ax.imshow(mask_rgba)
        if bbox_rot is not None:
            x, y, w, h = bbox_rot
            ax.add_patch(Rectangle((x, y), w, h, linewidth=1.2, edgecolor="cyan", linestyle="--", facecolor="none"))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    legend_handles = [
        Patch(color=(1.0, 0.2, 0.2), label="Necrosis (1)"),
        Patch(color=(1.0, 0.85, 0.0), label="Edema (2)"),
        Patch(color=(0.0, 0.9, 0.45), label="Enhancing Tumor (3/4)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"  Saved visual report: {save_path.name}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def generate_visual_reports(df: pd.DataFrame, patient_map: dict[str, Path]) -> None:
    """Save edge-case figures to reports/eda/ and display one interactive sample."""
    print(f"\nGenerating visual edge-case reports in: {REPORTS_DIR}")
    valid_core = df[df["core_lesions"] > 0]

    edge_cases = []
    if not valid_core.empty:
        smallest_row = valid_core.loc[valid_core["min_core_lesion_cc"].idxmin()]
        largest_row = valid_core.loc[valid_core["max_core_lesion_cc"].idxmax()]
        most_row = valid_core.loc[valid_core["core_lesions"].idxmax()]

        edge_cases.extend([
            (
                smallest_row["patient_id"],
                f"Smallest Core Lesion ({smallest_row['min_core_lesion_cc']} cc)",
                "smallest_lesion",
                REPORTS_DIR / "edge_01_smallest_lesion.png",
            ),
            (
                largest_row["patient_id"],
                f"Largest Core Lesion ({largest_row['max_core_lesion_cc']} cc)",
                "max_core",
                REPORTS_DIR / "edge_02_largest_lesion.png",
            ),
            (
                most_row["patient_id"],
                f"Most Core Lesions ({int(most_row['core_lesions'])} lesions)",
                "max_core",
                REPORTS_DIR / "edge_03_most_lesions.png",
            ),
        ])

    for pid, label, mode, out_path in edge_cases:
        render_patient_figure(patient_map[pid], case_label=label, focus_mode=mode, save_path=out_path, show=False)

    interactive_pid = "BraTS-MET-00086-000" if "BraTS-MET-00086-000" in patient_map else df.iloc[0]["patient_id"]
    row = df[df["patient_id"] == interactive_pid].iloc[0]
    interactive_label = (
        f"Interactive Sample | Core: {int(row['core_lesions'])} lesions ({row['core_total_cc']} cc)"
    )
    print(f"Opening interactive preview for {interactive_pid}...")
    render_patient_figure(patient_map[interactive_pid], case_label=interactive_label, focus_mode="max_core", show=True)


if __name__ == "__main__":
    summary_df, p_map = run_eda()
    generate_visual_reports(summary_df, p_map)
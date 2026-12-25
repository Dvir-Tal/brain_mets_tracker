from pathlib import Path
import json
import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt

# --- Project Paths ---
PROJECT_ROOT = Path(r"C:\Projects\brain_mets_tracker")
RAW_DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pretreat_masks"
    / "PKG - Pretreat-MetsToBrain-Masks"
    / "Pretreat-MetsToBrain-Masks"
)
SUMMARY_CSV = PROJECT_ROOT / "data" / "dataset_summary.csv"

KAGGLE_OUT_DIR = PROJECT_ROOT / "data" / "processed_kaggle"
VOLUMES_OUT_DIR = KAGGLE_OUT_DIR / "volumes"
SPLITS_CSV = KAGGLE_OUT_DIR / "splits.csv"
CONFIG_JSON = KAGGLE_OUT_DIR / "preprocess_config.json"

NIFTI_QC_DIR = PROJECT_ROOT / "data" / "processed_nifti_qc"
REPORTS_DIR = PROJECT_ROOT / "reports" / "preprocessing"

# --- Preprocessing Specification ---
MRI_CHANNELS = ["t1n", "t1c", "t2w", "t2f"]  # Fixed channel order: 0=t1n, 1=t1c, 2=t2w, 3=t2f
CLIP_PERCENTILES = {
    "t1c": (0.5, 99.9),  # Gentle upper clip to preserve small hyperintense enhancing mets
    "t1n": (0.5, 99.5),  # Standard clip to suppress scanner outliers
    "t2w": (0.5, 99.5),
    "t2f": (0.5, 99.5),
}
CROP_MARGIN = 4          # Padding around brain foreground bounding box (voxels)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42


def find_modality(patient_dir: Path, suffix: str) -> Path:
    """Locate a NIfTI file matching the given modality suffix."""
    match = next(patient_dir.glob(f"*-{suffix}.nii*"), None)
    if match is None:
        raise FileNotFoundError(f"Missing modality '{suffix}' in {patient_dir}")
    return match


def build_stratified_splits(summary_csv: Path) -> pd.DataFrame:
    """Create a reproducible 70/15/15 split stratified by lesion count and tiny-lesion presence."""
    if not summary_csv.exists():
        raise FileNotFoundError(f"Run 01_explore_data.py first. Missing: {summary_csv}")

    df = pd.read_csv(summary_csv).copy()

    def assign_stratum(row: pd.Series) -> str:
        n_lesions = row["core_lesions"]
        has_tiny = row["min_core_lesion_cc"] < 0.1
        if n_lesions == 1:
            return "single_lesion"
        if n_lesions <= 5:
            return "multi_2to5_tiny" if has_tiny else "multi_2to5_nontiny"
        return "high_burden_6plus"

    df["stratum"] = df.apply(assign_stratum, axis=1)

    holdout_ratio = VAL_RATIO + TEST_RATIO
    train_df, temp_df = train_test_split(
        df,
        test_size=holdout_ratio,
        random_state=RANDOM_SEED,
        stratify=df["stratum"],
    )
    test_fraction_of_holdout = TEST_RATIO / holdout_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_fraction_of_holdout,
        random_state=RANDOM_SEED,
        stratify=temp_df["stratum"],
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    splits_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    splits_df = splits_df.sort_values("patient_id").reset_index(drop=True)
    return splits_df


def compute_foreground_bbox(
    volumes: list[np.ndarray],
    mask: np.ndarray,
    margin: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Compute a 3D bounding box enclosing all non-zero brain and mask voxels plus margin."""
    fg = mask > 0
    for vol in volumes:
        fg |= vol > 0

    coords = np.argwhere(fg)
    if coords.size == 0:
        shape = mask.shape
        return (0, 0, 0), shape

    min_idx = np.maximum(coords.min(axis=0) - margin, 0)
    max_idx = np.minimum(coords.max(axis=0) + margin + 1, np.array(mask.shape))
    return tuple(int(v) for v in min_idx), tuple(int(v) for v in max_idx)


def normalize_modality(vol: np.ndarray, low_pct: float, high_pct: float) -> np.ndarray:
    """Apply foreground-only percentile clipping followed by Z-score normalization."""
    out = np.zeros_like(vol, dtype=np.float32)
    fg = vol > 0
    if not np.any(fg):
        return out

    vals = vol[fg]
    lo, hi = np.percentile(vals, [low_pct, high_pct])
    clipped = np.clip(vals, lo, hi)
    mean = float(clipped.mean())
    std = float(clipped.std())
    out[fg] = (clipped - mean) / max(std, 1e-6)
    return out


def shift_affine_for_crop(affine: np.ndarray, crop_min: tuple[int, int, int]) -> np.ndarray:
    """Update a NIfTI affine matrix so world coordinates remain accurate after cropping."""
    new_affine = affine.copy().astype(np.float64)
    offset = np.array(crop_min, dtype=np.float64)
    new_affine[:3, 3] = new_affine[:3, :3] @ offset + new_affine[:3, 3]
    return new_affine


def export_npz_to_nifti(npz_path: Path, out_dir: Path) -> None:
    """Export a preprocessed .npz volume back into interactive .nii.gz files for 3D Slicer / ITK-SNAP."""
    data = np.load(npz_path)
    image = data["image"].astype(np.float32)  # (4, H, W, D)
    mask = data["mask"].astype(np.uint8)      # (H, W, D)
    cropped_affine = data["cropped_affine"]

    pid = npz_path.stem
    patient_out = out_dir / pid
    patient_out.mkdir(parents=True, exist_ok=True)

    for ch_idx, mod in enumerate(MRI_CHANNELS):
        img_nii = nib.Nifti1Image(image[ch_idx], cropped_affine)
        nib.save(img_nii, patient_out / f"{pid}-{mod}-preproc.nii.gz")

    mask_nii = nib.Nifti1Image(mask, cropped_affine)
    nib.save(mask_nii, patient_out / f"{pid}-seg-preproc.nii.gz")


def save_qc_figure(
    patient_id: str,
    raw_cropped: dict[str, np.ndarray],
    norm_cropped: dict[str, np.ndarray],
    mask_cropped: np.ndarray,
    out_path: Path,
) -> None:
    """Save a before/after normalization QC figure showing slices and foreground intensity histograms."""
    core = (mask_cropped == 1) | (mask_cropped == 3)
    z_scores = core.sum(axis=(0, 1))
    best_z = int(np.argmax(z_scores)) if z_scores.max() > 0 else mask_cropped.shape[2] // 2

    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    fig.suptitle(
        f"Preprocessing QC | {patient_id} | Cropped Shape: {mask_cropped.shape} | Slice z={best_z}",
        fontsize=13,
        fontweight="bold",
    )

    for col, mod in enumerate(MRI_CHANNELS):
        raw_vol = raw_cropped[mod]
        norm_vol = norm_cropped[mod]
        lo_p, hi_p = CLIP_PERCENTILES[mod]

        # Row 0: Raw cropped slice
        axes[0, col].imshow(np.rot90(raw_vol[:, :, best_z]), cmap="gray")
        axes[0, col].set_title(f"{mod} Raw (Cropped)", fontsize=10)
        axes[0, col].axis("off")

        # Row 1: Normalized cropped slice
        axes[1, col].imshow(np.rot90(norm_vol[:, :, best_z]), cmap="gray", vmin=-2.5, vmax=3.5)
        axes[1, col].set_title(f"{mod} Z-Score [{lo_p}%, {hi_p}%]", fontsize=10)
        axes[1, col].axis("off")

        # Row 2: Foreground intensity histogram after normalization
        fg_vals = norm_vol[raw_vol > 0]
        axes[2, col].hist(fg_vals, bins=60, color="#2b6cb0", alpha=0.85)
        axes[2, col].axvline(0.0, color="red", linestyle="--", linewidth=1.0)
        axes[2, col].set_title(
            f"FG mean={fg_vals.mean():.2f}, std={fg_vals.std():.2f}\nrange=[{fg_vals.min():.1f}, {fg_vals.max():.1f}]",
            fontsize=9,
        )
        axes[2, col].set_xlabel("Normalized Intensity")
        if col == 0:
            axes[2, col].set_ylabel("Voxel Count")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_preprocessing() -> None:
    """Execute stratified splitting, foreground cropping, modality-aware normalization, and export."""
    VOLUMES_OUT_DIR.mkdir(parents=True, exist_ok=True)
    NIFTI_QC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    splits_df = build_stratified_splits(SUMMARY_CSV)

    # Pick 3 representative QC patients (one per split) for interactive NIfTI export
    qc_patient_ids = []
    for split_name in ["train", "val", "test"]:
        subset = splits_df[splits_df["split"] == split_name]
        if split_name == "train" and "BraTS-MET-00086-000" in set(subset["patient_id"]):
            qc_patient_ids.append("BraTS-MET-00086-000")
        else:
            qc_patient_ids.append(str(subset.iloc[0]["patient_id"]))
    qc_patient_set = set(qc_patient_ids)
    visual_qc_pid = qc_patient_ids[0]

    print(f"Starting preprocessing for {len(splits_df)} patients...")
    print(f"Clipping spec: {CLIP_PERCENTILES} | Foreground margin: {CROP_MARGIN} voxels")

    meta_rows = []
    total_raw_voxels = 0
    total_cropped_voxels = 0

    for _, row in tqdm(splits_df.iterrows(), total=len(splits_df), desc="Preprocessing MRI volumes", unit="patient"):
        pid = str(row["patient_id"])
        pdir = RAW_DATA_ROOT / pid

        # Load canonical RAS+ volumes
        seg_img = nib.as_closest_canonical(nib.load(find_modality(pdir, "seg")))
        seg_vol = np.rint(seg_img.get_fdata()).astype(np.uint8)
        orig_affine = seg_img.affine.astype(np.float64)
        orig_shape = seg_vol.shape

        raw_vols = {}
        for mod in MRI_CHANNELS:
            m_img = nib.as_closest_canonical(nib.load(find_modality(pdir, mod)))
            raw_vols[mod] = m_img.get_fdata(dtype=np.float32)

        # Compute brain foreground bounding box
        crop_min, crop_max = compute_foreground_bbox(list(raw_vols.values()), seg_vol, margin=CROP_MARGIN)
        slc = tuple(slice(lo, hi) for lo, hi in zip(crop_min, crop_max))

        mask_cropped = seg_vol[slc].astype(np.uint8)
        cropped_affine = shift_affine_for_crop(orig_affine, crop_min)

        raw_cropped = {}
        norm_cropped = {}
        for mod in MRI_CHANNELS:
            rc = raw_vols[mod][slc]
            lo_p, hi_p = CLIP_PERCENTILES[mod]
            nc = normalize_modality(rc, lo_p, hi_p)
            raw_cropped[mod] = rc
            norm_cropped[mod] = nc

        # Stack channels into (4, H, W, D) float16 for compact & fast Kaggle loading
        image_stack = np.stack([norm_cropped[mod] for mod in MRI_CHANNELS], axis=0).astype(np.float16)

        npz_path = VOLUMES_OUT_DIR / f"{pid}.npz"
        np.savez_compressed(
            npz_path,
            image=image_stack,
            mask=mask_cropped,
            crop_min=np.array(crop_min, dtype=np.int16),
            crop_max=np.array(crop_max, dtype=np.int16),
            orig_shape=np.array(orig_shape, dtype=np.int16),
            orig_affine=orig_affine,
            cropped_affine=cropped_affine,
        )

        # Export interactive .nii.gz files for the 3 QC patients
        if pid in qc_patient_set:
            export_npz_to_nifti(npz_path, NIFTI_QC_DIR)

        # Generate visual before/after QC report for one sample patient
        if pid == visual_qc_pid:
            save_qc_figure(
                patient_id=pid,
                raw_cropped=raw_cropped,
                norm_cropped=norm_cropped,
                mask_cropped=mask_cropped,
                out_path=REPORTS_DIR / f"qc_before_after_{pid}.png",
            )

        total_raw_voxels += int(np.prod(orig_shape))
        total_cropped_voxels += int(np.prod(mask_cropped.shape))

        meta_rows.append({
            "patient_id": pid,
            "split": row["split"],
            "stratum": row["stratum"],
            "npz_file": f"volumes/{pid}.npz",
            "orig_h": orig_shape[0],
            "orig_w": orig_shape[1],
            "orig_d": orig_shape[2],
            "crop_h": mask_cropped.shape[0],
            "crop_w": mask_cropped.shape[1],
            "crop_d": mask_cropped.shape[2],
            "crop_min": str(crop_min),
            "crop_max": str(crop_max),
            "core_lesions": int(row["core_lesions"]),
            "core_total_cc": float(row["core_total_cc"]),
            "min_core_lesion_cc": float(row["min_core_lesion_cc"]),
            "file_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
        })

    manifest_df = pd.DataFrame(meta_rows)
    manifest_df.to_csv(SPLITS_CSV, index=False)

    # Save preprocessing configuration for exact reproducibility at inference time
    config = {
        "channels": MRI_CHANNELS,
        "clip_percentiles": CLIP_PERCENTILES,
        "crop_margin": CROP_MARGIN,
        "normalization": "foreground_zscore_background_zero",
        "image_dtype": "float16",
        "mask_dtype": "uint8",
        "labels": {"0": "background", "1": "necrosis", "2": "edema", "3": "enhancing_tumor"},
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "random_seed": RANDOM_SEED,
    }
    with open(CONFIG_JSON, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # --- Engineering Verification Summary ---
    total_size_mb = manifest_df["file_size_mb"].sum()
    voxel_reduction_pct = 100.0 * (1.0 - total_cropped_voxels / total_raw_voxels)

    print("\n================ PREPROCESSING SUMMARY ================")
    print(f"Processed patients: {len(manifest_df)}")
    print(f"Total Kaggle package size: {total_size_mb:.1f} MB ({total_size_mb / 1024:.2f} GB)")
    print(f"Average voxel reduction from cropping: {voxel_reduction_pct:.1f}%")
    print(
        f"Cropped shape range — "
        f"H: [{manifest_df['crop_h'].min()}, {manifest_df['crop_h'].max()}], "
        f"W: [{manifest_df['crop_w'].min()}, {manifest_df['crop_w'].max()}], "
        f"D: [{manifest_df['crop_d'].min()}, {manifest_df['crop_d'].max()}]"
    )

    print("\nSplit balance verification:")
    for split_name in ["train", "val", "test"]:
        sub = manifest_df[manifest_df["split"] == split_name]
        tiny_pct = 100.0 * (sub["min_core_lesion_cc"] < 0.1).mean()
        print(
            f"  {split_name:5s} | n={len(sub):3d} | median lesions={sub['core_lesions'].median():.1f} "
            f"| tiny (<0.1cc)={tiny_pct:.1f}% | median core={sub['core_total_cc'].median():.2f} cc"
        )

    print(f"\nOutputs saved:")
    print(f"  - Kaggle dataset folder : {KAGGLE_OUT_DIR}")
    print(f"  - Split manifest        : {SPLITS_CSV}")
    print(f"  - Preprocessing config  : {CONFIG_JSON}")
    print(f"  - Interactive NIfTI QC  : {NIFTI_QC_DIR} ({qc_patient_ids})")
    print(f"  - Visual QC report      : {REPORTS_DIR / f'qc_before_after_{visual_qc_pid}.png'}")


if __name__ == "__main__":
    run_preprocessing()
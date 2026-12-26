import argparse
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage


MODALITY_KEYS = {
    "PRE": "t1",
    "POST": "t1c",
    "T2": "t2",
    "FLAIR": "flair",
}


def find_complete_timepoints(patient_dir: Path) -> list[tuple[str, dict[str, Path]]]:
    """Return chronologically sorted (date_str, {t1, t1c, t2, flair}) for complete 4-modality dates."""
    timepoints = []
    for date_dir in sorted(p for p in patient_dir.iterdir() if p.is_dir()):
        found = {}
        for nii in date_dir.glob("*.nii.gz"):
            stem = nii.name.replace(".nii.gz", "")
            for suffix, key in MODALITY_KEYS.items():
                if stem.endswith(f"_{suffix}"):
                    found[key] = nii
        if len(found) == 4:
            timepoints.append((date_dir.name, found))
    return timepoints


def resample_isotropic(img: sitk.Image, spacing=(1.0, 1.0, 1.0)) -> sitk.Image:
    orig_spacing = img.GetSpacing()
    orig_size = img.GetSize()
    new_size = [
        int(round(osz * ospc / nspc))
        for osz, ospc, nspc in zip(orig_size, orig_spacing, spacing)
    ]
    return sitk.Resample(
        img,
        new_size,
        sitk.Transform(),
        sitk.sitkLinear,
        img.GetOrigin(),
        spacing,
        img.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )


def rigid_register(fixed: sitk.Image, moving: sitk.Image) -> sitk.Transform:
    """3D Rigid Registration (Euler3DTransform + Mattes Mutual Information)."""
    fixed_f = sitk.Cast(fixed, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving, sitk.sitkFloat32)

    initial_tx = sitk.CenteredTransformInitializer(
        fixed_f,
        moving_f,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.10)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=150,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(initial_tx, inPlace=False)
    return reg.Execute(fixed_f, moving_f)


def build_brain_mask(t1c_arr: np.ndarray) -> np.ndarray:
    """Create a clean binary brain mask (works for skull-stripped NIfTI volumes)."""
    mask = t1c_arr > np.percentile(t1c_arr[t1c_arr > 0], 1) if np.any(t1c_arr > 0) else t1c_arr > 0
    labeled, n_comp = ndimage.label(mask)
    if n_comp > 1:
        sizes = ndimage.sum(mask, labeled, range(1, n_comp + 1))
        mask = labeled == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(mask).astype(np.uint8)


def zscore_normalize(vol: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(vol, dtype=np.float32)
    m = mask.astype(bool)
    if not np.any(m):
        return out
    vals = vol[m]
    mean, std = float(vals.mean()), float(vals.std())
    if std > 1e-6:
        out[m] = np.clip((vals - mean) / std, -5.0, 5.0)
    return out


def process_patient(patient_dir: Path, out_root: Path, max_timepoints: int = 5) -> None:
    patient_id = patient_dir.name
    timepoints = find_complete_timepoints(patient_dir)[:max_timepoints]
    if len(timepoints) < 2:
        print(f"[SKIP] {patient_id}: only {len(timepoints)} complete 4-modality timepoints.")
        return

    out_dir = out_root / patient_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Processing {patient_id} ({len(timepoints)} timepoints) ===")

    # Reference T0 POST (T1c) in 1x1x1 mm isotropic space
    t0_date, t0_files = timepoints[0]
    ref_img = resample_isotropic(sitk.ReadImage(str(t0_files["t1c"]), sitk.sitkFloat32))

    for idx, (date_str, files) in enumerate(timepoints):
        print(f"  [{idx + 1}/{len(timepoints)}] {date_str} — registering to {t0_date}...")
        t1c_mov = sitk.ReadImage(str(files["t1c"]), sitk.sitkFloat32)

        if idx == 0:
            tx_to_ref = sitk.Transform()
        else:
            tx_to_ref = rigid_register(ref_img, t1c_mov)

        # Resample all 4 modalities into T0 reference grid: [T1, T1c, T2, FLAIR]
        channels = {}
        for key in ("t1", "t1c", "t2", "flair"):
            mov_img = sitk.ReadImage(str(files[key]), sitk.sitkFloat32)
            # If intra-session modality has different geometry, align to its own T1c first
            aligned = sitk.Resample(
                mov_img, ref_img, tx_to_ref, sitk.sitkLinear, 0.0, sitk.sitkFloat32
            )
            # SimpleITK array is (Z, Y, X) -> transpose to (X, Y, Z) to match BraTS convention
            channels[key] = np.transpose(sitk.GetArrayFromImage(aligned), (2, 1, 0))

        brain_mask = build_brain_mask(channels["t1c"])
        image_4ch = np.stack(
            [zscore_normalize(channels[k], brain_mask) for k in ("t1", "t1c", "t2", "flair")],
            axis=0,
        )

        out_path = out_dir / f"{patient_id}_{date_str}.npz"
        np.savez_compressed(
            out_path,
            image=image_4ch.astype(np.float32),
            t1c=channels["t1c"].astype(np.float32),
            brain_mask=brain_mask,
            spacing_mm=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            scan_date=date_str,
            patient_id=patient_id,
        )
        print(f"    Saved -> {out_path} | shape={image_4ch.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit & rigid-register Yale-Brain-Mets longitudinal scans.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/longitudinal_raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/longitudinal_processed"))
    parser.add_argument("--patient", type=str, default=None, help="Process a single patient ID (optional)")
    parser.add_argument("--audit-only", action="store_true", help="Only print summary of complete timepoints")
    args = parser.parse_args()

    patients = sorted(p for p in args.raw_dir.iterdir() if p.is_dir())
    if args.patient:
        patients = [p for p in patients if p.name == args.patient]

    if args.audit_only:
        print(f"{'Patient ID':<20} | {'Complete 4-Mod Dates':<20} | Dates")
        print("-" * 80)
        for p in patients:
            tps = find_complete_timepoints(p)
            dates = ", ".join(d for d, _ in tps)
            print(f"{p.name:<20} | {len(tps):<20} | {dates}")
        return

    for p in patients:
        process_patient(p, args.out_dir)


if __name__ == "__main__":
    main()
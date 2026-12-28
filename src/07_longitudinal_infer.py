import argparse
import importlib.util
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def load_train_module(train_script: Path):
    spec = importlib.util.spec_from_file_location("train_kaggle_mod", str(train_script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model(train_mod, ckpt_path: Path, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    # Extract state_dict regardless of checkpoint wrapper format
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state_dict = ckpt[key]
                break
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    # Strip DataParallel 'module.' prefix if trained on multi-GPU (T4 x2)
    state_dict = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }

    # Build model using HybridSegResNet3D from 03_train_kaggle.py
    model_cls = getattr(train_mod, "HybridSegResNet3D", None)
    if model_cls is None:
        raise RuntimeError("Could not find HybridSegResNet3D in src/03_train_kaggle.py")

    model = model_cls()
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def sliding_window_infer(
    model: torch.nn.Module,
    image_4ch: np.ndarray,
    patch_size: int = 96,
    overlap: float = 0.5,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """3D sliding-window inference returning integer class mask (X, Y, Z)."""
    c, x, y, z = image_4ch.shape
    stride = max(1, int(patch_size * (1.0 - overlap)))

    # Pad volume if smaller than patch_size
    pad_x = max(0, patch_size - x)
    pad_y = max(0, patch_size - y)
    pad_z = max(0, patch_size - z)
    vol = np.pad(image_4ch, ((0, 0), (0, pad_x), (0, pad_y), (0, pad_z)), mode="constant")
    _, px, py, pz = vol.shape

    def _starts(length: int) -> list[int]:
        pts = list(range(0, max(1, length - patch_size + 1), stride))
        if pts[-1] != length - patch_size:
            pts.append(length - patch_size)
        return pts

    xs, ys, zs = _starts(px), _starts(py), _starts(pz)
    prob_sum = None
    count_map = np.zeros((px, py, pz), dtype=np.float32)

    use_amp = device.type == "cuda"
    for sx in xs:
        for sy in ys:
            for sz in zs:
                patch = vol[:, sx:sx + patch_size, sy:sy + patch_size, sz:sz + patch_size]
                inp = torch.from_numpy(patch[None]).to(device=device, dtype=torch.float32)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    out = model(inp)
                    if isinstance(out, (tuple, list)):
                        out = out[0]
                    # Support both multi-class (softmax) and multi-label BraTS regions (sigmoid)
                    if out.shape[1] == 3:
                        probs = torch.sigmoid(out)[0].float().cpu().numpy()
                    else:
                        probs = F.softmax(out, dim=1)[0].float().cpu().numpy()

                if prob_sum is None:
                    prob_sum = np.zeros((probs.shape[0], px, py, pz), dtype=np.float32)

                prob_sum[:, sx:sx + patch_size, sy:sy + patch_size, sz:sz + patch_size] += probs
                count_map[sx:sx + patch_size, sy:sy + patch_size, sz:sz + patch_size] += 1.0

    probs_avg = prob_sum / np.maximum(count_map[None], 1.0)
    probs_avg = probs_avg[:, :x, :y, :z]

    # Convert probabilities to BraTS-style integer mask: 0=BG, 1=NCR/TC, 2=ED/WT, 3=ET
    if probs_avg.shape[0] == 3:
        # Multi-label [WT, TC, ET]
        wt, tc, et = probs_avg[0] > 0.5, probs_avg[1] > 0.5, probs_avg[2] > 0.5
        mask = np.zeros((x, y, z), dtype=np.uint8)
        mask[wt] = 2
        mask[tc] = 1
        mask[et] = 3
    else:
        mask = np.argmax(probs_avg, axis=0).astype(np.uint8)

    return mask


def run_patient(
    patient_dir: Path,
    out_root: Path,
    model: torch.nn.Module,
    device: torch.device,
    patch_size: int,
    overlap: float,
) -> None:
    npz_files = sorted(patient_dir.glob("*.npz"))
    if not npz_files:
        return

    out_dir = out_root / patient_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Inference: {patient_dir.name} ({len(npz_files)} timepoints) ===")

    for idx, npz_path in enumerate(npz_files, 1):
        data = dict(np.load(npz_path, allow_pickle=True))
        image = data["image"]
        brain_mask = data["brain_mask"].astype(bool)

        print(f"  [{idx}/{len(npz_files)}] {npz_path.name} | shape={image.shape}...")
        pred_mask = sliding_window_infer(
            model, image, patch_size=patch_size, overlap=overlap, device=device
        )
        # Keep predictions strictly inside brain mask
        pred_mask[~brain_mask] = 0

        vox_total = int((pred_mask > 0).sum())
        vox_et = int((pred_mask == 3).sum())
        print(f"    Predicted tumor voxels: total={vox_total} (ET={vox_et})")

        data["pred_mask"] = pred_mask
        out_path = out_dir / npz_path.name
        np.savez_compressed(out_path, **data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HybridSegResNet3D inference on registered longitudinal scans.")
    parser.add_argument("--in-dir", type=Path, default=Path("data/longitudinal_processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/longitudinal_predicted"))
    parser.add_argument("--ckpt", type=Path, default=Path("outputs/checkpoints/best_model.pth"))
    parser.add_argument("--train-script", type=Path, default=Path("src/03_train_kaggle.py"))
    parser.add_argument("--patient", type=str, default=None, help="Run single patient ID (optional)")
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--overlap", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_mod = load_train_module(args.train_script)
    model = load_model(train_mod, args.ckpt, device)

    patients = sorted(p for p in args.in_dir.iterdir() if p.is_dir())
    if args.patient:
        patients = [p for p in patients if p.name == args.patient]

    for p in patients:
        run_patient(p, args.out_dir, model, device, args.patch_size, args.overlap)


if __name__ == "__main__":
    main()
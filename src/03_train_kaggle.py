"""
3D Hybrid SegResNet-Transformer training pipeline for Brain Metastasis Segmentation.

Architecture:
    - 3D SegResNet-style residual encoder/decoder for crisp localization of tiny (<0.1 cc) metastases.
    - 2-layer 3D Multi-Head Self-Attention Transformer bottleneck at 8x8x8 spatial resolution
      for whole-brain global anatomical context at minimal VRAM overhead.
    - Deep supervision heads at intermediate decoder scales for faster convergence.

Target Formulation (BraTS-MET overlapping regions, Sigmoid):
    - Channel 0: Whole Tumor (WT)     = labels {1, 2, 3}
    - Channel 1: Tumor Core (TC)      = labels {1, 3}
    - Channel 2: Enhancing Tumor (ET) = label  {3}

Loss Function:
    - Weighted 3D Soft Dice + Binary Focal Loss (gamma=2.0).

Usage on Kaggle:
    python 03_train_kaggle.py --data-dir /kaggle/input/brain-mets-preprocessed --out-dir /kaggle/working/run_baseline --epochs 40
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend for Kaggle / servers
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.ndimage import label as cc_label
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# =============================================================================
# 1. Reproducibility & AMP Compatibility Helpers
# =============================================================================

def seed_everything(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_autocast_ctx(enabled: bool):
    """Return a PyTorch 2.x-compatible CUDA autocast context manager."""
    if not enabled:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def create_grad_scaler(enabled: bool):
    """Return a PyTorch 2.x-compatible GradScaler."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


# =============================================================================
# 2. Target Conversion & Lesion-Aware 3D Patch Dataset
# =============================================================================

def mask_to_brats_regions(mask: np.ndarray) -> np.ndarray:
    """
    Convert integer mask {0, 1, 2, 3} into 3 overlapping BraTS binary channels:
        0: WT (Whole Tumor: 1 | 2 | 3)
        1: TC (Tumor Core: 1 | 3)
        2: ET (Enhancing Tumor: 3)
    """
    wt = (mask > 0).astype(np.float32)
    tc = ((mask == 1) | (mask == 3)).astype(np.float32)
    et = (mask == 3).astype(np.float32)
    return np.stack([wt, tc, et], axis=0)


def pad_to_min_shape(
    image: np.ndarray,
    mask: np.ndarray,
    min_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad (C, H, W, D) image and (H, W, D) mask symmetrically if smaller than min_shape."""
    _, h, w, d = image.shape
    pad_h = max(0, min_shape[0] - h)
    pad_w = max(0, min_shape[1] - w)
    pad_d = max(0, min_shape[2] - d)
    if pad_h == 0 and pad_w == 0 and pad_d == 0:
        return image, mask

    ph = (pad_h // 2, pad_h - pad_h // 2)
    pw = (pad_w // 2, pad_w - pad_w // 2)
    pd_ = (pad_d // 2, pad_d - pad_d // 2)
    image = np.pad(image, ((0, 0), ph, pw, pd_), mode="constant", constant_values=0)
    mask = np.pad(mask, (ph, pw, pd_), mode="constant", constant_values=0)
    return image, mask


class BrainMetsPatchDataset(Dataset):
    """
    3D patch dataset with optional in-RAM float16 caching and tumor-core-biased sampling.
    Sampling 75% tumor-centered patches (biased toward Tumor Core / tiny lesions) and
    25% random foreground patches balances tiny-lesion recall with false-positive control.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        data_dir: Path,
        patch_size: tuple[int, int, int] = (128, 128, 128),
        patches_per_patient: int = 2,
        fg_tumor_prob: float = 0.75,
        cache_in_ram: bool = True,
    ) -> None:
        self.records = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.patches_per_patient = patches_per_patient
        self.fg_tumor_prob = fg_tumor_prob
        self.cache_in_ram = cache_in_ram
        self.cache: dict[str, dict[str, np.ndarray]] = {}

        if self.cache_in_ram:
            print(f"Caching {len(self.records)} training volumes in RAM (float16)...")
            for _, row in tqdm(self.records.iterrows(), total=len(self.records), desc="Caching train"):
                pid = str(row["patient_id"])
                self.cache[pid] = self._load_patient(self.data_dir / str(row["npz_file"]))

    def _load_patient(self, npz_path: Path) -> dict[str, np.ndarray]:
        with np.load(npz_path) as data:
            image = data["image"]  # (4, H, W, D) float16
            mask = data["mask"]    # (H, W, D) uint8

        image, mask = pad_to_min_shape(image, mask, self.patch_size)

        # Precompute compact coordinate pools for fast O(1) patch center sampling
        tc_coords = np.argwhere((mask == 1) | (mask == 3))
        wt_coords = np.argwhere(mask > 0)
        if len(tc_coords) > 20000:
            idx = np.random.choice(len(tc_coords), size=20000, replace=False)
            tc_coords = tc_coords[idx]
        if len(wt_coords) > 20000:
            idx = np.random.choice(len(wt_coords), size=20000, replace=False)
            wt_coords = wt_coords[idx]

        return {
            "image": image,
            "mask": mask,
            "tc_coords": tc_coords.astype(np.int16),
            "wt_coords": wt_coords.astype(np.int16),
        }

    def __len__(self) -> int:
        return len(self.records) * self.patches_per_patient

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.records.iloc[idx % len(self.records)]
        pid = str(row["patient_id"])
        sample = self.cache[pid] if self.cache_in_ram else self._load_patient(self.data_dir / str(row["npz_file"]))

        image = sample["image"]
        mask = sample["mask"]
        _, h, w, d = image.shape
        ph, pw, pd_ = self.patch_size

        use_tumor = (np.random.rand() < self.fg_tumor_prob) and (len(sample["wt_coords"]) > 0)
        if use_tumor:
            # 80% of tumor patches focus on Tumor Core (crucial for tiny enhancing metastases)
            pool = sample["tc_coords"] if (len(sample["tc_coords"]) > 0 and np.random.rand() < 0.8) else sample["wt_coords"]
            center = pool[np.random.randint(0, len(pool))].astype(np.int32)
            # Add spatial jitter so lesions appear across varied positions inside the patch
            jitter = np.random.randint(-ph // 4, ph // 4 + 1, size=3)
            center = center + jitter
            sh = int(np.clip(center[0] - ph // 2, 0, h - ph))
            sw = int(np.clip(center[1] - pw // 2, 0, w - pw))
            sd = int(np.clip(center[2] - pd_ // 2, 0, d - pd_))
        else:
            sh = np.random.randint(0, max(1, h - ph + 1))
            sw = np.random.randint(0, max(1, w - pw + 1))
            sd = np.random.randint(0, max(1, d - pd_ + 1))

        img_patch = image[:, sh:sh + ph, sw:sw + pw, sd:sd + pd_].astype(np.float32)
        msk_patch = mask[sh:sh + ph, sw:sw + pw, sd:sd + pd_]
        target = mask_to_brats_regions(msk_patch)

        return torch.from_numpy(img_patch), torch.from_numpy(target)


# =============================================================================
# 3. Fast On-GPU 3D Robustness Augmentations (Modality Dropout + Blur + Drift)
# =============================================================================

@torch.no_grad()
def gpu_augment_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    modality_dropout_prob: float = 0.25,
    aniso_blur_prob: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Execute fast 3D spatial, intensity, blur, and modality-dropout augmentations directly on GPU.
    images:  (B, 4, H, W, D)  channels: [t1n=0, t1c=1, t2w=2, t2f=3]
    targets: (B, 3, H, W, D)  channels: [WT=0, TC=1, ET=2]
    """
    b, c, _, _, _ = images.shape
    imgs = images.clone()
    tgts = targets.clone()

    for i in range(b):
        # 1. Random 3D axis flips (p=0.5 per axis)
        flip_dims = [dim for dim in (1, 2, 3) if torch.rand(1).item() < 0.5]
        if flip_dims:
            imgs[i] = torch.flip(imgs[i], dims=flip_dims)
            tgts[i] = torch.flip(tgts[i], dims=flip_dims)

        # 2. Random 90-degree axial rotation in the (H, W) plane
        k_rot = int(torch.randint(0, 4, (1,)).item())
        if k_rot > 0:
            imgs[i] = torch.rot90(imgs[i], k=k_rot, dims=(1, 2))
            tgts[i] = torch.rot90(tgts[i], k=k_rot, dims=(1, 2))

        fg_mask = imgs[i].abs().sum(dim=0, keepdim=True) > 1e-6

        # 3. Scanner domain-shift simulation: per-modality scale, shift, and Gaussian noise
        for ch in range(c):
            if torch.rand(1).item() < 0.40:
                scale = 0.85 + 0.30 * torch.rand(1).item()
                shift = -0.15 + 0.30 * torch.rand(1).item()
                imgs[i, ch] = imgs[i, ch] * scale + shift
            if torch.rand(1).item() < 0.30:
                noise_std = 0.02 + 0.08 * torch.rand(1).item()
                imgs[i, ch] = imgs[i, ch] + torch.randn_like(imgs[i, ch]) * noise_std

        # 4. Random anisotropic blur on one sequence (mimics low-res thick-slice clinical scans)
        if torch.rand(1).item() < aniso_blur_prob:
            blur_ch = int(torch.randint(0, c, (1,)).item())
            axis = int(torch.randint(0, 3, (1,)).item())
            ksize = [1, 1, 1]
            pad = [0, 0, 0]
            ksize[axis] = 5
            pad[axis] = 2
            ch_vol = imgs[i, blur_ch].unsqueeze(0).unsqueeze(0)
            imgs[i, blur_ch] = F.avg_pool3d(
                ch_vol, kernel_size=tuple(ksize), stride=1, padding=tuple(pad)
            )[0, 0]

        # Preserve exact zero background
        imgs[i] = imgs[i] * fg_mask

        # 5. Modality Dropout (builds resilience to missing sequences in longitudinal datasets)
        if torch.rand(1).item() < modality_dropout_prob:
            if torch.rand(1).item() < 0.15:
                # Occasionally drop t1c so the network also extracts fallback cues from FLAIR/T2/T1n
                imgs[i, 1] = 0.0
            else:
                # More commonly drop 1 or 2 auxiliary modalities while keeping t1c intact
                aux_channels = [0, 2, 3]
                n_drop = 2 if torch.rand(1).item() < 0.25 else 1
                chosen = torch.randperm(len(aux_channels))[:n_drop].tolist()
                for idx in chosen:
                    imgs[i, aux_channels[idx]] = 0.0

    return imgs, tgts


# =============================================================================
# 4. Hybrid Architecture: 3D SegResNet + 3D Transformer Bottleneck
# =============================================================================

class ResBlock3D(nn.Module):
    """Pre-activation 3D residual block (GroupNorm -> SiLU -> Conv3d)."""

    def __init__(self, channels: int, groups: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, channels), channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(groups, channels), channels)
        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.dropout(self.act(self.norm2(h))))
        return x + h


class TransformerBottleneck3D(nn.Module):
    """
    3D Multi-Head Self-Attention bottleneck operating over 8x8x8 = 512 spatial tokens.
    Adds global whole-brain context with negligible VRAM overhead.
    """

    def __init__(
        self,
        dim: int,
        grid_size: tuple[int, int, int] = (8, 8, 8),
        num_heads: int = 8,
        num_layers: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.pos_embed = nn.Parameter(torch.zeros(1, dim, *grid_size))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        pos = self.pos_embed
        if (d, h, w) != self.grid_size:
            pos = F.interpolate(pos, size=(d, h, w), mode="trilinear", align_corners=False)

        tokens = (x + pos).flatten(2).transpose(1, 2)  # (B, D*H*W, C)
        tokens = self.norm(self.encoder(tokens))
        out = tokens.transpose(1, 2).reshape(b, c, d, h, w)
        return x + out


class HybridSegResNet3D(nn.Module):
    """
    3D Hybrid CNN-Transformer for Brain Metastasis Segmentation (~14.7M params).
    Combines SegResNet local feature precision with Transformer global context.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        widths: tuple[int, int, int, int, int] = (24, 48, 96, 192, 256),
        deep_supervision: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.deep_supervision = deep_supervision
        c0, c1, c2, c3, c4 = widths

        # Encoder (128^3 -> 64^3 -> 32^3 -> 16^3 -> 8^3)
        self.stem = nn.Conv3d(in_channels, c0, kernel_size=3, padding=1, bias=False)
        self.enc0 = ResBlock3D(c0)

        self.down1 = nn.Conv3d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc1 = nn.Sequential(ResBlock3D(c1), ResBlock3D(c1))

        self.down2 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = nn.Sequential(ResBlock3D(c2), ResBlock3D(c2))

        self.down3 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc3 = nn.Sequential(ResBlock3D(c3, dropout=dropout), ResBlock3D(c3, dropout=dropout))

        self.down4 = nn.Conv3d(c3, c4, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc4 = ResBlock3D(c4, dropout=dropout)

        # Global 3D Transformer Bottleneck
        self.transformer = TransformerBottleneck3D(
            dim=c4, grid_size=(8, 8, 8), num_heads=8, num_layers=2, dropout=dropout
        )

        # Decoder (additive SegResNet skips for high speed and low VRAM)
        self.up3 = nn.Conv3d(c4, c3, kernel_size=1, bias=False)
        self.dec3 = ResBlock3D(c3)

        self.up2 = nn.Conv3d(c3, c2, kernel_size=1, bias=False)
        self.dec2 = ResBlock3D(c2)

        self.up1 = nn.Conv3d(c2, c1, kernel_size=1, bias=False)
        self.dec1 = ResBlock3D(c1)

        self.up0 = nn.Conv3d(c1, c0, kernel_size=1, bias=False)
        self.dec0 = ResBlock3D(c0)

        self.head = nn.Sequential(
            nn.GroupNorm(min(8, c0), c0),
            nn.SiLU(inplace=True),
            nn.Conv3d(c0, out_channels, kernel_size=1),
        )

        if deep_supervision:
            self.ds_head1 = nn.Conv3d(c1, out_channels, kernel_size=1)
            self.ds_head2 = nn.Conv3d(c2, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor):
        s0 = self.enc0(self.stem(x))
        s1 = self.enc1(self.down1(s0))
        s2 = self.enc2(self.down2(s1))
        s3 = self.enc3(self.down3(s2))
        b = self.transformer(self.enc4(self.down4(s3)))

        d3 = self.dec3(F.interpolate(self.up3(b), size=s3.shape[2:], mode="trilinear", align_corners=False) + s3)
        d2 = self.dec2(F.interpolate(self.up2(d3), size=s2.shape[2:], mode="trilinear", align_corners=False) + s2)
        d1 = self.dec1(F.interpolate(self.up1(d2), size=s1.shape[2:], mode="trilinear", align_corners=False) + s1)
        d0 = self.dec0(F.interpolate(self.up0(d1), size=s0.shape[2:], mode="trilinear", align_corners=False) + s0)

        out = self.head(d0)
        if self.training and self.deep_supervision:
            ds1 = F.interpolate(self.ds_head1(d1), size=x.shape[2:], mode="trilinear", align_corners=False)
            ds2 = F.interpolate(self.ds_head2(d2), size=x.shape[2:], mode="trilinear", align_corners=False)
            return out, [ds1, ds2]
        return out


# =============================================================================
# 5. Loss Function: 3D Dice + Focal Loss with Deep Supervision
# =============================================================================

class DiceFocalLoss3D(nn.Module):
    """
    Combined Soft Dice Loss (squared denominator) + Binary Focal Loss (gamma=2.0)
    over BraTS overlapping regions [WT, TC, ET], with extra focus on TC and ET.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        lambda_dice: float = 1.0,
        lambda_focal: float = 1.0,
        region_weights: tuple[float, float, float] = (1.0, 1.2, 1.2),
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.lambda_dice = lambda_dice
        self.lambda_focal = lambda_focal
        self.smooth = smooth
        self.register_buffer("region_weights", torch.tensor(region_weights, dtype=torch.float32))

    def _compute_single(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute loss in float32 for numerical stability under AMP
        logits_f = logits.float()
        targets_f = targets.float()
        probs = torch.sigmoid(logits_f)

        dims = (0, 2, 3, 4)
        inter = (probs * targets_f).sum(dim=dims)
        denom = (probs.pow(2) + targets_f.pow(2)).sum(dim=dims)
        dice_loss = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)

        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        pt = torch.exp(-bce)
        focal_loss = ((1.0 - pt).pow(self.gamma) * bce).mean(dim=dims)

        weights = self.region_weights.to(logits.device)
        weights = weights / weights.sum()
        return ((self.lambda_dice * dice_loss + self.lambda_focal * focal_loss) * weights).sum()

    def forward(self, preds, targets: torch.Tensor) -> torch.Tensor:
        if isinstance(preds, tuple):
            main_out, ds_outs = preds
            total = self._compute_single(main_out, targets)
            for w, ds in zip([0.25, 0.125], ds_outs):
                total = total + w * self._compute_single(ds, targets)
            return total / 1.375
        return self._compute_single(preds, targets)


# =============================================================================
# 6. Fast Gaussian Sliding-Window 3D Inference & Clinical Metrics
# =============================================================================

def make_gaussian_weight_map(patch_size: tuple[int, int, int], sigma_scale: float = 0.125) -> torch.Tensor:
    """Create a 3D Gaussian importance map to smoothly blend overlapping sliding-window patches."""
    axes = []
    for size in patch_size:
        coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        g = np.exp(-0.5 * (coords / (2.0 * sigma_scale)) ** 2)
        axes.append(g)
    weight_3d = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    weight_3d = np.clip(weight_3d, 1e-3, 1.0)
    return torch.from_numpy(weight_3d).unsqueeze(0).unsqueeze(0)  # (1, 1, pH, pW, pD)


def get_evenly_spaced_starts(dim_size: int, patch_size: int, overlap: float) -> list[int]:
    """Compute evenly spaced sliding-window start indices with guaranteed full coverage."""
    if dim_size <= patch_size:
        return [0]
    step = max(1, int(round(patch_size * (1.0 - overlap))))
    n_windows = math.ceil((dim_size - patch_size) / step) + 1
    starts = np.linspace(0, dim_size - patch_size, num=n_windows)
    return sorted(set(int(round(s)) for s in starts))


@torch.no_grad()
def sliding_window_inference_3d(
    model: nn.Module,
    image_np: np.ndarray,
    patch_size: tuple[int, int, int],
    overlap: float,
    device: torch.device,
    use_amp: bool,
    sw_batch_size: int = 4,
    gaussian_weight: torch.Tensor | None = None,
) -> np.ndarray:
    """
    Run Gaussian-blended 3D sliding-window inference on a single (4, H, W, D) volume.
    Returns probability volume of shape (3, H, W, D) in float32.
    """
    orig_h, orig_w, orig_d = image_np.shape[1:]
    dummy_mask = np.zeros((orig_h, orig_w, orig_d), dtype=np.uint8)
    padded_img, _ = pad_to_min_shape(image_np, dummy_mask, patch_size)
    _, h, w, d = padded_img.shape
    ph, pw, pd_ = patch_size

    h_starts = get_evenly_spaced_starts(h, ph, overlap)
    w_starts = get_evenly_spaced_starts(w, pw, overlap)
    d_starts = get_evenly_spaced_starts(d, pd_, overlap)
    coords = [(sh, sw, sd) for sh in h_starts for sw in w_starts for sd in d_starts]

    if gaussian_weight is None:
        gaussian_weight = make_gaussian_weight_map(patch_size)
    weight_gpu = gaussian_weight.to(device)

    prob_sum = torch.zeros((3, h, w, d), dtype=torch.float32, device=device)
    weight_sum = torch.zeros((1, h, w, d), dtype=torch.float32, device=device)

    model.eval()
    for start in range(0, len(coords), sw_batch_size):
        batch_coords = coords[start:start + sw_batch_size]
        patches = np.stack(
            [padded_img[:, sh:sh + ph, sw:sw + pw, sd:sd + pd_] for sh, sw, sd in batch_coords],
            axis=0,
        ).astype(np.float32)
        patches_t = torch.from_numpy(patches).to(device, non_blocking=True)

        with get_autocast_ctx(use_amp):
            logits = model(patches_t)
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.sigmoid(logits).float()

        for b_idx, (sh, sw, sd) in enumerate(batch_coords):
            prob_sum[:, sh:sh + ph, sw:sw + pw, sd:sd + pd_] += probs[b_idx] * weight_gpu[0]
            weight_sum[:, sh:sh + ph, sw:sw + pw, sd:sd + pd_] += weight_gpu[0]

    full_probs = (prob_sum / weight_sum.clamp_min(1e-6)).cpu().numpy()

    # Unpad if padding was applied
    pad_h = h - orig_h
    pad_w = w - orig_w
    pad_d = d - orig_d
    if pad_h > 0 or pad_w > 0 or pad_d > 0:
        sh0 = pad_h // 2
        sw0 = pad_w // 2
        sd0 = pad_d // 2
        full_probs = full_probs[:, sh0:sh0 + orig_h, sw0:sw0 + orig_w, sd0:sd0 + orig_d]

    return full_probs


def probs_to_brats_labels(probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Reconstruct discrete BraTS labels {0, 1, 2, 3} from overlapping region probabilities [WT, TC, ET]:
        2 = Edema (WT only)
        1 = Necrosis (TC without ET)
        3 = Enhancing Tumor (ET)
    """
    wt = probs[0] >= threshold
    tc = probs[1] >= threshold
    et = probs[2] >= threshold

    seg = np.zeros(probs.shape[1:], dtype=np.uint8)
    seg[wt] = 2
    seg[tc] = 1
    seg[et] = 3
    return seg


def compute_region_dice(pred_bin: np.ndarray, target_bin: np.ndarray) -> float:
    """Compute Dice coefficient for a single 3D binary region."""
    pred_sum = int(pred_bin.sum())
    tgt_sum = int(target_bin.sum())
    if pred_sum == 0 and tgt_sum == 0:
        return 1.0
    if pred_sum == 0 or tgt_sum == 0:
        return 0.0
    inter = int(np.logical_and(pred_bin, target_bin).sum())
    return float(2.0 * inter / (pred_sum + tgt_sum))


def compute_lesion_detection_metrics(
    pred_tc: np.ndarray,
    gt_tc: np.ndarray,
    min_voxels: int = 5,
) -> tuple[int, int, int]:
    """
    Compute lesion-level TP, FN, FP counts on Tumor Core (26-connected components >= min_voxels).
    A ground-truth lesion is counted as detected (TP) if overlapped by >= 1 predicted core voxel.
    """
    struct = np.ones((3, 3, 3), dtype=int)

    gt_lbl, n_gt = cc_label(gt_tc, structure=struct)
    pred_lbl, n_pred = cc_label(pred_tc, structure=struct)

    # Filter tiny noise components below min_voxels
    gt_counts = np.bincount(gt_lbl.ravel())
    valid_gt_ids = [i for i in range(1, n_gt + 1) if gt_counts[i] >= min_voxels]

    pred_counts = np.bincount(pred_lbl.ravel())
    valid_pred_ids = [i for i in range(1, n_pred + 1) if pred_counts[i] >= min_voxels]

    valid_pred_mask = np.isin(pred_lbl, valid_pred_ids) if valid_pred_ids else np.zeros_like(pred_tc, dtype=bool)
    valid_gt_mask = np.isin(gt_lbl, valid_gt_ids) if valid_gt_ids else np.zeros_like(gt_tc, dtype=bool)

    tp = 0
    for gid in valid_gt_ids:
        if np.any(valid_pred_mask[gt_lbl == gid]):
            tp += 1
    fn = len(valid_gt_ids) - tp

    fp = 0
    for pid in valid_pred_ids:
        if not np.any(valid_gt_mask[pred_lbl == pid]):
            fp += 1

    return tp, fn, fp


# =============================================================================
# 7. Validation Prediction Visualization & Training Curve Plotting
# =============================================================================

def norm_slice_for_display(slice_2d: np.ndarray) -> np.ndarray:
    """Contrast-normalize a z-scored slice for clean grayscale visualization."""
    nz = slice_2d[slice_2d != 0]
    if nz.size == 0:
        return np.zeros_like(slice_2d, dtype=np.float32)
    lo, hi = np.percentile(nz, [1, 99.5])
    return np.clip((slice_2d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def make_mask_rgba(mask_2d: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Convert discrete BraTS mask {0, 1, 2, 3} into an RGBA overlay."""
    rgba = np.zeros((*mask_2d.shape, 4), dtype=np.float32)
    rgba[mask_2d == 1] = [1.0, 0.2, 0.2, alpha]          # Necrosis (Red)
    rgba[mask_2d == 2] = [1.0, 0.85, 0.0, alpha * 0.65]  # Edema (Yellow)
    rgba[mask_2d == 3] = [0.0, 0.9, 0.45, alpha]         # Enhancing Tumor (Green)
    return rgba


def save_prediction_overlay(
    patient_id: str,
    image_4ch: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    dice_scores: dict[str, float],
    epoch: int,
    out_path: Path,
) -> None:
    """Save a 2x3 visual comparison of MRI sequences, Ground Truth, and Model Prediction."""
    gt_core = (gt_mask == 1) | (gt_mask == 3)
    z_scores = gt_core.sum(axis=(0, 1))
    if z_scores.max() == 0:
        z_scores = (gt_mask > 0).sum(axis=(0, 1))
    best_z = int(np.argmax(z_scores))

    t1c_s = np.rot90(norm_slice_for_display(image_4ch[1, :, :, best_z].astype(np.float32)))
    t2f_s = np.rot90(norm_slice_for_display(image_4ch[3, :, :, best_z].astype(np.float32)))
    gt_rgba = make_mask_rgba(np.rot90(gt_mask[:, :, best_z]))
    pred_rgba = make_mask_rgba(np.rot90(pred_mask[:, :, best_z]))

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle(
        f"Validation Prediction | {patient_id} (Epoch {epoch}, z={best_z}) | "
        f"Dice WT={dice_scores['wt']:.3f}, TC={dice_scores['tc']:.3f}, ET={dice_scores['et']:.3f}",
        fontsize=12,
        fontweight="bold",
    )

    panels = [
        (axes[0, 0], t1c_s, None, "T1 Post-Contrast (t1c)"),
        (axes[0, 1], t1c_s, gt_rgba, "T1c + Ground Truth"),
        (axes[0, 2], t1c_s, pred_rgba, "T1c + Model Prediction"),
        (axes[1, 0], t2f_s, None, "T2-FLAIR (t2f)"),
        (axes[1, 1], t2f_s, gt_rgba, "FLAIR + Ground Truth"),
        (axes[1, 2], t2f_s, pred_rgba, "FLAIR + Model Prediction"),
    ]

    for ax, base, overlay, title in panels:
        ax.imshow(base, cmap="gray")
        if overlay is not None:
            ax.imshow(overlay)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    legend_handles = [
        Patch(color=(1.0, 0.2, 0.2), label="Necrosis (1)"),
        Patch(color=(1.0, 0.85, 0.0), label="Edema (2)"),
        Patch(color=(0.0, 0.9, 0.45), label="Enhancing Tumor (3)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_training_curves(history_df: pd.DataFrame, out_path: Path) -> None:
    """Plot training loss, validation Dice scores (WT/TC/ET), and lesion sensitivity."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Dice+Focal Loss", color="#2b6cb0", lw=2)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    val_df = history_df.dropna(subset=["val_mean_dice"])
    if not val_df.empty:
        axes[1].plot(val_df["epoch"], val_df["val_wt_dice"], label="WT Dice", marker="o", lw=1.8)
        axes[1].plot(val_df["epoch"], val_df["val_tc_dice"], label="TC Dice", marker="s", lw=1.8)
        axes[1].plot(val_df["epoch"], val_df["val_et_dice"], label="ET Dice", marker="^", lw=1.8)
        axes[1].plot(val_df["epoch"], val_df["val_mean_dice"], label="Mean Dice", color="black", ls="--", lw=2)
        axes[1].set_ylim(0, 1.0)
        axes[1].set_title("Validation 3D Dice Scores")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Dice")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        axes[2].plot(val_df["epoch"], val_df["val_lesion_recall"], label="TC Lesion Recall", marker="o", color="#2f855a", lw=1.8)
        axes[2].plot(val_df["epoch"], val_df["val_lesion_precision"], label="TC Lesion Precision", marker="s", color="#c53030", lw=1.8)
        axes[2].set_ylim(0, 1.0)
        axes[2].set_title("Validation Lesion Detection (TC >= 5 vox)")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Score")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# =============================================================================
# 8. Validation Loop & 3D Export for Downstream 3D Brain Visualization
# =============================================================================

def select_showcase_val_patients(val_df: pd.DataFrame) -> list[str]:
    """Select 4 diverse validation cases: tiny lesion, median, large, and high-burden multi-lesion."""
    chosen: list[str] = []
    candidates = [
        val_df.loc[val_df["min_core_lesion_cc"].idxmin(), "patient_id"],
        val_df.loc[val_df["core_lesions"].idxmax(), "patient_id"],
        val_df.loc[val_df["core_total_cc"].idxmax(), "patient_id"],
        val_df.iloc[len(val_df) // 2]["patient_id"],
    ]
    for pid in candidates:
        pid_str = str(pid)
        if pid_str not in chosen:
            chosen.append(pid_str)
    for pid in val_df["patient_id"].astype(str):
        if len(chosen) >= 4:
            break
        if pid not in chosen:
            chosen.append(pid)
    return chosen


def run_validation(
    model: nn.Module,
    val_df: pd.DataFrame,
    val_cache: dict[str, dict[str, np.ndarray]],
    data_dir: Path,
    patch_size: tuple[int, int, int],
    overlap: float,
    device: torch.device,
    use_amp: bool,
    sw_batch_size: int,
    gaussian_weight: torch.Tensor,
    showcase_ids: set[str],
    epoch: int,
    save_overlays_dir: Path | None = None,
    save_3d_volumes_dir: Path | None = None,
) -> dict[str, float]:
    """Evaluate full-volume 3D sliding-window Dice and lesion-level detection metrics on val set."""
    wt_list, tc_list, et_list = [], [], []
    total_tp, total_fn, total_fp = 0, 0, 0
    per_patient_rows = []

    for _, row in val_df.iterrows():
        pid = str(row["patient_id"])
        if pid in val_cache:
            sample = val_cache[pid]
        else:
            with np.load(data_dir / str(row["npz_file"])) as d:
                sample = {
                    "image": d["image"],
                    "mask": d["mask"],
                    "cropped_affine": d["cropped_affine"],
                    "orig_affine": d["orig_affine"],
                    "crop_min": d["crop_min"],
                    "orig_shape": d["orig_shape"],
                }

        image = sample["image"]
        gt_mask = sample["mask"]
        gt_regions = mask_to_brats_regions(gt_mask)

        probs = sliding_window_inference_3d(
            model=model,
            image_np=image,
            patch_size=patch_size,
            overlap=overlap,
            device=device,
            use_amp=use_amp,
            sw_batch_size=sw_batch_size,
            gaussian_weight=gaussian_weight,
        )

        pred_wt = probs[0] >= 0.5
        pred_tc = probs[1] >= 0.5
        pred_et = probs[2] >= 0.5

        wt_d = compute_region_dice(pred_wt, gt_regions[0] > 0.5)
        tc_d = compute_region_dice(pred_tc, gt_regions[1] > 0.5)
        et_d = compute_region_dice(pred_et, gt_regions[2] > 0.5)

        tp, fn, fp = compute_lesion_detection_metrics(pred_tc, gt_regions[1] > 0.5, min_voxels=5)
        total_tp += tp
        total_fn += fn
        total_fp += fp

        wt_list.append(wt_d)
        tc_list.append(tc_d)
        et_list.append(et_d)
        per_patient_rows.append({
            "patient_id": pid,
            "wt_dice": round(wt_d, 4),
            "tc_dice": round(tc_d, 4),
            "et_dice": round(et_d, 4),
            "tp": tp,
            "fn": fn,
            "fp": fp,
        })

        if pid in showcase_ids and (save_overlays_dir is not None or save_3d_volumes_dir is not None):
            pred_mask = probs_to_brats_labels(probs, threshold=0.5)
            if save_overlays_dir is not None:
                save_prediction_overlay(
                    patient_id=pid,
                    image_4ch=image,
                    gt_mask=gt_mask,
                    pred_mask=pred_mask,
                    dice_scores={"wt": wt_d, "tc": tc_d, "et": et_d},
                    epoch=epoch,
                    out_path=save_overlays_dir / f"val_pred_{pid}.png",
                )
            if save_3d_volumes_dir is not None:
                save_3d_volumes_dir.mkdir(parents=True, exist_ok=True)
                # Export compact 3D volume bundle ready for Stage 4 interactive 3D brain mesh viewer
                np.savez_compressed(
                    save_3d_volumes_dir / f"{pid}_pred3d.npz",
                    t1c=image[1].astype(np.float16),
                    brain_mask=(np.abs(image).sum(axis=0) > 1e-4).astype(np.uint8),
                    gt_mask=gt_mask.astype(np.uint8),
                    pred_mask=pred_mask.astype(np.uint8),
                    pred_probs=probs.astype(np.float16),
                    cropped_affine=sample["cropped_affine"],
                    orig_affine=sample["orig_affine"],
                    crop_min=sample["crop_min"],
                    orig_shape=sample["orig_shape"],
                )

    mean_wt = float(np.mean(wt_list))
    mean_tc = float(np.mean(tc_list))
    mean_et = float(np.mean(et_list))
    mean_all = (mean_wt + mean_tc + mean_et) / 3.0
    recall = float(total_tp / max(total_tp + total_fn, 1))
    precision = float(total_tp / max(total_tp + total_fp, 1))

    if save_overlays_dir is not None:
        pd.DataFrame(per_patient_rows).to_csv(save_overlays_dir.parent / "best_val_per_patient.csv", index=False)

    return {
        "val_wt_dice": mean_wt,
        "val_tc_dice": mean_tc,
        "val_et_dice": mean_et,
        "val_mean_dice": mean_all,
        "val_lesion_recall": recall,
        "val_lesion_precision": precision,
        "val_tp": total_tp,
        "val_fn": total_fn,
        "val_fp": total_fp,
    }


# =============================================================================
# 9. Main Training Orchestrator
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 3D HybridSegResNet-Transformer on Brain Metastases.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to processed_kaggle folder containing splits.csv and volumes/.")
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs/hybrid_segresnet_baseline"), help="Output directory for checkpoints and reports.")
    parser.add_argument("--epochs", type=int, default=40, help="Total training epochs (40 for baseline smoke run, 180 for full run).")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-step batch size (2 fits comfortably on a single 16GB T4).")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (effective batch = batch_size * grad_accum).")
    parser.add_argument("--patches-per-patient", type=int, default=2, help="Number of 3D patches sampled per patient each epoch.")
    parser.add_argument("--patch-size", type=int, default=128, help="Cubic 3D patch size (must be divisible by 16).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate for AdamW.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Linear learning rate warmup epochs.")
    parser.add_argument("--val-interval", type=int, default=5, help="Run full 3D sliding-window validation every N epochs.")
    parser.add_argument("--sw-overlap", type=float, default=0.45, help="Sliding-window overlap fraction during validation.")
    parser.add_argument("--sw-batch-size", type=int, default=4, help="Number of 3D patches evaluated per forward pass in validation.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--no-cache", action="store_true", help="Disable in-RAM caching if host RAM is limited.")
    parser.add_argument("--resume", type=Path, default=None, help="Path to last_checkpoint.pth to resume training.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    # parse_known_args keeps compatibility if executed inside a Jupyter/Kaggle notebook cell
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = args.out_dir / "val_predictions"
    pred_3d_dir = args.out_dir / "val_pred_volumes_3d"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    print(f"Device: {device} | GPUs available: {n_gpus} | AMP FP16: {use_amp}")
    if n_gpus > 0:
        print(f"GPU 0: {torch.cuda.get_device_name(0)}")

    splits_csv = args.data_dir / "splits.csv"
    if not splits_csv.exists():
        raise FileNotFoundError(f"Could not find splits.csv at {splits_csv}")

    splits_df = pd.read_csv(splits_csv)
    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    print(f"Loaded manifest | Train: {len(train_df)} | Val: {len(val_df)}")

    patch_size = (args.patch_size, args.patch_size, args.patch_size)
    cache_in_ram = not args.no_cache

    train_dataset = BrainMetsPatchDataset(
        df=train_df,
        data_dir=args.data_dir,
        patch_size=patch_size,
        patches_per_patient=args.patches_per_patient,
        fg_tumor_prob=0.75,
        cache_in_ram=cache_in_ram,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # Cache validation volumes in RAM (30 patients ~= 1.2 GB) for fast sliding-window validation
    val_cache: dict[str, dict[str, np.ndarray]] = {}
    if cache_in_ram:
        print(f"Caching {len(val_df)} validation volumes in RAM (float16)...")
        for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Caching val"):
            pid = str(row["patient_id"])
            with np.load(args.data_dir / str(row["npz_file"])) as d:
                val_cache[pid] = {
                    "image": d["image"],
                    "mask": d["mask"],
                    "cropped_affine": d["cropped_affine"],
                    "orig_affine": d["orig_affine"],
                    "crop_min": d["crop_min"],
                    "orig_shape": d["orig_shape"],
                }

    showcase_ids = set(select_showcase_val_patients(val_df))
    print(f"Showcase validation patients for visual & 3D export: {sorted(showcase_ids)}")

    # Build model, loss, optimizer, scheduler
    base_model = HybridSegResNet3D(
        in_channels=4,
        out_channels=3,
        widths=(24, 48, 96, 192, 256),
        deep_supervision=True,
        dropout=0.1,
    ).to(device)

    n_params_m = sum(p.numel() for p in base_model.parameters()) / 1e6
    print(f"Model: HybridSegResNet3D | Parameters: {n_params_m:.2f}M")

    model: nn.Module = base_model
    if n_gpus > 1 and args.batch_size >= 2:
        print(f"Enabling DataParallel across {n_gpus} GPUs.")
        model = nn.DataParallel(base_model)

    criterion = DiceFocalLoss3D(
        gamma=2.0,
        lambda_dice=1.0,
        lambda_focal=1.0,
        region_weights=(1.0, 1.2, 1.2),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < args.warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, args.warmup_epochs))
        progress = (epoch_idx - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = create_grad_scaler(use_amp)
    gaussian_weight = make_gaussian_weight_map(patch_size)

    # Save run configuration for reproducibility
    run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_config["model_params_millions"] = round(n_params_m, 3)
    with open(args.out_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    start_epoch = 1
    best_score = -1.0
    history: list[dict] = []

    if args.resume is not None and args.resume.exists():
        print(f"Resuming training from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        base_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        history = list(ckpt.get("history", []))
        print(f"Resumed at epoch {start_epoch} | Previous best score: {best_score:.4f}")

    # =========================================================================
    # Main Epoch Loop
    # =========================================================================
    train_start_time = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        n_steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs:03d}", leave=False)
        for step, (images, targets) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # Fast on-GPU augmentations (flips, 90-deg rot, noise, anisotropic blur, modality dropout)
            images, targets = gpu_augment_batch(images, targets)

            with get_autocast_ctx(use_amp):
                preds = model(images)
                loss = criterion(preds, targets) / args.grad_accum

            scaler.scale(loss).backward()

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            step_loss = float(loss.item() * args.grad_accum)
            running_loss += step_loss
            n_steps += 1
            pbar.set_postfix(loss=f"{running_loss / n_steps:.4f}")

        scheduler.step()
        train_loss = running_loss / max(n_steps, 1)
        current_lr = optimizer.param_groups[0]["lr"]

        row_log = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "train_loss": round(train_loss, 5),
            "val_wt_dice": np.nan,
            "val_tc_dice": np.nan,
            "val_et_dice": np.nan,
            "val_mean_dice": np.nan,
            "val_lesion_recall": np.nan,
            "val_lesion_precision": np.nan,
            "epoch_sec": round(time.time() - ep_t0, 1),
        }

        should_validate = (epoch % args.val_interval == 0) or (epoch == args.epochs) or (epoch == 1)
        if should_validate:
            val_metrics = run_validation(
                model=base_model,
                val_df=val_df,
                val_cache=val_cache,
                data_dir=args.data_dir,
                patch_size=patch_size,
                overlap=args.sw_overlap,
                device=device,
                use_amp=use_amp,
                sw_batch_size=args.sw_batch_size,
                gaussian_weight=gaussian_weight,
                showcase_ids=showcase_ids,
                epoch=epoch,
                save_overlays_dir=None,
                save_3d_volumes_dir=None,
            )
            row_log.update({
                "val_wt_dice": round(val_metrics["val_wt_dice"], 4),
                "val_tc_dice": round(val_metrics["val_tc_dice"], 4),
                "val_et_dice": round(val_metrics["val_et_dice"], 4),
                "val_mean_dice": round(val_metrics["val_mean_dice"], 4),
                "val_lesion_recall": round(val_metrics["val_lesion_recall"], 4),
                "val_lesion_precision": round(val_metrics["val_lesion_precision"], 4),
                "epoch_sec": round(time.time() - ep_t0, 1),
            })

            # Model selection score prioritizes clinical Tumor Core & Enhancing Tumor
            selection_score = (
                0.25 * val_metrics["val_wt_dice"]
                + 0.40 * val_metrics["val_tc_dice"]
                + 0.35 * val_metrics["val_et_dice"]
            )

            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | Loss: {train_loss:.4f} | LR: {current_lr:.2e} | "
                f"Val Dice [WT: {val_metrics['val_wt_dice']:.3f}, TC: {val_metrics['val_tc_dice']:.3f}, "
                f"ET: {val_metrics['val_et_dice']:.3f}, Mean: {val_metrics['val_mean_dice']:.3f}] | "
                f"Lesion Rec: {val_metrics['val_lesion_recall']:.3f} Prec: {val_metrics['val_lesion_precision']:.3f} | "
                f"{row_log['epoch_sec']}s"
            )

            if selection_score > best_score:
                best_score = selection_score
                torch.save(
                    {
                        "epoch": epoch,
                        "best_score": best_score,
                        "val_metrics": val_metrics,
                        "model_state_dict": base_model.state_dict(),
                        "config": run_config,
                    },
                    args.out_dir / "best_model.pth",
                )
                print(f"  -> New best model saved (weighted score={best_score:.4f}). Updating prediction overlays...")
                run_validation(
                    model=base_model,
                    val_df=val_df[val_df["patient_id"].isin(showcase_ids)],
                    val_cache=val_cache,
                    data_dir=args.data_dir,
                    patch_size=patch_size,
                    overlap=args.sw_overlap,
                    device=device,
                    use_amp=use_amp,
                    sw_batch_size=args.sw_batch_size,
                    gaussian_weight=gaussian_weight,
                    showcase_ids=showcase_ids,
                    epoch=epoch,
                    save_overlays_dir=overlays_dir,
                    save_3d_volumes_dir=None,
                )
        else:
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | Loss: {train_loss:.4f} | "
                f"LR: {current_lr:.2e} | {row_log['epoch_sec']}s"
            )

        history.append(row_log)
        history_df = pd.DataFrame(history)
        history_df.to_csv(args.out_dir / "training_history.csv", index=False)
        save_training_curves(history_df, args.out_dir / "training_curves.png")

        # Always save resumable last checkpoint
        torch.save(
            {
                "epoch": epoch,
                "best_score": best_score,
                "model_state_dict": base_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "history": history,
                "config": run_config,
            },
            args.out_dir / "last_checkpoint.pth",
        )

    # =========================================================================
    # Final Export: Load Best Weights & Save 3D Prediction Volumes for Showcase
    # =========================================================================
    best_ckpt_path = args.out_dir / "best_model.pth"
    if best_ckpt_path.exists():
        print("\nLoading best model weights to export full validation report and 3D prediction volumes...")
        best_ckpt = torch.load(best_ckpt_path, map_location=device)
        base_model.load_state_dict(best_ckpt["model_state_dict"])
        best_epoch = int(best_ckpt["epoch"])
        final_metrics = run_validation(
            model=base_model,
            val_df=val_df,
            val_cache=val_cache,
            data_dir=args.data_dir,
            patch_size=patch_size,
            overlap=args.sw_overlap,
            device=device,
            use_amp=use_amp,
            sw_batch_size=args.sw_batch_size,
            gaussian_weight=gaussian_weight,
            showcase_ids=showcase_ids,
            epoch=best_epoch,
            save_overlays_dir=overlays_dir,
            save_3d_volumes_dir=pred_3d_dir,
        )
        total_min = (time.time() - train_start_time) / 60.0
        print("\n================ TRAINING COMPLETE ================")
        print(f"Total time: {total_min:.1f} min | Best Epoch: {best_epoch}")
        print(
            f"Best Val Dice — WT: {final_metrics['val_wt_dice']:.4f} | "
            f"TC: {final_metrics['val_tc_dice']:.4f} | "
            f"ET: {final_metrics['val_et_dice']:.4f} | "
            f"Mean: {final_metrics['val_mean_dice']:.4f}"
        )
        print(
            f"Lesion Detection (TC >= 5 vox) — Recall: {final_metrics['val_lesion_recall']:.4f} | "
            f"Precision: {final_metrics['val_lesion_precision']:.4f} "
            f"(TP={final_metrics['val_tp']}, FN={final_metrics['val_fn']}, FP={final_metrics['val_fp']})"
        )
        print(f"Outputs saved in: {args.out_dir}")


if __name__ == "__main__":
    main()
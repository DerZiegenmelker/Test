import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# -----------------------------
# Utility helpers
# -----------------------------

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def list_images(images_dir: Path) -> List[Path]:
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(sorted(images_dir.rglob(f"*{ext}")))
    return files


@dataclass
class PadInfo:
    top: int
    bottom: int
    left: int
    right: int


def pad_to_divisible(img: np.ndarray, divisor: int = 32) -> Tuple[np.ndarray, PadInfo]:
    h, w = img.shape[:2]
    new_h = (h + divisor - 1) // divisor * divisor
    new_w = (w + divisor - 1) // divisor * divisor
    pad_h = new_h - h
    pad_w = new_w - w
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    if img.ndim == 2:
        img_padded = cv2.copyMakeBorder(img, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101)
    else:
        img_padded = cv2.copyMakeBorder(img, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101)
    return img_padded, PadInfo(top=top, bottom=bottom, left=left, right=right)


def unpad(img: np.ndarray, pad: PadInfo) -> np.ndarray:
    h, w = img.shape[:2]
    return img[pad.top : h - pad.bottom, pad.left : w - pad.right]


def to_tensor(img: np.ndarray) -> torch.Tensor:
    # HWC (uint8 [0,255]) -> CHW float32 [0,1]
    if img.ndim == 2:
        img = img[:, :, None]
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img)


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    # HxW uint8 {0,255} or {0,1} -> 1xHxW float32 {0,1}
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = (mask > 127).astype(np.float32)
    mask = mask[None, :, :]
    return torch.from_numpy(mask)


def tensor_to_mask(pred: torch.Tensor) -> np.ndarray:
    # 1xHxW -> HxW uint8
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    pred_np = pred.squeeze().cpu().numpy().astype(np.uint8) * 255
    return pred_np


# -----------------------------
# Dataset
# -----------------------------

class SegmentationDataset(Dataset):
    def __init__(
        self,
        images_dir: Path,
        masks_dir: Optional[Path] = None,
        augment: bool = False,
    ) -> None:
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.augment = augment
        self.image_paths = list_images(images_dir)
        if masks_dir is not None:
            self.mask_paths = [self._mask_for_image(p) for p in self.image_paths]
        else:
            self.mask_paths = [None] * len(self.image_paths)

    def _mask_for_image(self, img_path: Path) -> Path:
        # Match mask by same filename in masks_dir
        return (self.masks_dir / img_path.name) if self.masks_dir is not None else img_path

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = None
        if self.mask_paths[idx] is not None and self.masks_dir is not None:
            mask_path = self.mask_paths[idx]
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f"Failed to read mask: {mask_path}")

        # Simple paired augmentations
        if self.augment:
            # Horizontal flip
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(np.flip(img, axis=1))
                if mask is not None:
                    mask = np.ascontiguousarray(np.flip(mask, axis=1))
            # Vertical flip
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(np.flip(img, axis=0))
                if mask is not None:
                    mask = np.ascontiguousarray(np.flip(mask, axis=0))
            # 90-degree rotations
            k = np.random.choice([0, 1, 2, 3])
            if k:
                img = np.ascontiguousarray(np.rot90(img, k))
                if mask is not None:
                    mask = np.ascontiguousarray(np.rot90(mask, k))

        img_t = to_tensor(img)
        if mask is not None:
            mask_t = mask_to_tensor(mask)
            return img_t, mask_t, str(img_path)
        else:
            return img_t, None, str(img_path)


# -----------------------------
# Model: Lightweight UNet
# -----------------------------

class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )
        self.down1 = DoubleConv(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(c2, c3)
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = DoubleConv(c3, c4)
        self.pool4 = nn.MaxPool2d(2)

        self.bottom = DoubleConv(c4, c5)

        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(c5, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(c4, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(c2, c1)

        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        p1 = self.pool1(d1)
        d2 = self.down2(p1)
        p2 = self.pool2(d2)
        d3 = self.down3(p2)
        p3 = self.pool3(d3)
        d4 = self.down4(p3)
        p4 = self.pool4(d4)

        b = self.bottom(p4)

        u4 = self.up4(b)
        u4 = torch.cat([u4, d4], dim=1)
        u4 = self.conv4(u4)
        u3 = self.up3(u4)
        u3 = torch.cat([u3, d3], dim=1)
        u3 = self.conv3(u3)
        u2 = self.up2(u3)
        u2 = torch.cat([u2, d2], dim=1)
        u2 = self.conv2(u2)
        u1 = self.up1(u2)
        u1 = torch.cat([u1, d1], dim=1)
        u1 = self.conv1(u1)

        out = self.out_conv(u1)
        return out


# -----------------------------
# Losses and metrics
# -----------------------------

class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        intersection = (probs * targets).sum(dim=1)
        denominator = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2 * intersection + self.eps) / (denominator + self.eps)
        return 1 - dice.mean()


def compute_iou(logits: torch.Tensor, targets: torch.Tensor) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1) - intersection
    iou = ((intersection + 1e-6) / (union + 1e-6)).mean().item()
    return float(iou)


# -----------------------------
# Training and evaluation
# -----------------------------

@dataclass
class TrainConfig:
    images_dir: Path
    masks_dir: Path
    val_split: float
    epochs: int
    batch_size: int
    lr: float
    num_workers: int
    checkpoint_dir: Path
    device: str


def split_dataset(paths: List[Path], val_split: float = 0.1, seed: int = 42) -> Tuple[List[Path], List[Path]]:
    rng = np.random.RandomState(seed)
    idxs = np.arange(len(paths))
    rng.shuffle(idxs)
    val_size = int(len(paths) * val_split)
    val_idxs = idxs[:val_size].tolist()
    train_idxs = idxs[val_size:].tolist()
    return [paths[i] for i in train_idxs], [paths[i] for i in val_idxs]


def train_model(cfg: TrainConfig) -> Path:
    ensure_dir(cfg.checkpoint_dir)

    full_dataset = SegmentationDataset(cfg.images_dir, cfg.masks_dir, augment=True)
    train_imgs, val_imgs = split_dataset(full_dataset.image_paths, cfg.val_split)

    train_ds = SegmentationDataset(cfg.images_dir, cfg.masks_dir, augment=True)
    val_ds = SegmentationDataset(cfg.images_dir, cfg.masks_dir, augment=False)

    # Filter datasets by selected splits
    train_ds.image_paths = train_imgs
    train_ds.mask_paths = [train_ds._mask_for_image(p) for p in train_imgs]
    val_ds.image_paths = val_imgs
    val_ds.mask_paths = [val_ds._mask_for_image(p) for p in val_imgs]

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True
    )

    device = torch.device(cfg.device)
    model = UNet(in_channels=3, base_channels=32).to(device)
    bce = nn.BCEWithLogitsLoss()
    dice = DiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    best_val = float("inf")
    best_ckpt_path = cfg.checkpoint_dir / "best_model.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs} [train]")
        for images, masks, _ in pbar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            # Pad inputs to be divisible by 32 to avoid UNet size issues
            padded_images = []
            padded_masks = []
            pad_infos: List[PadInfo] = []
            for i in range(images.shape[0]):
                img_np = (images[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                mask_np = (masks[i].squeeze().cpu().numpy() * 255).astype(np.uint8)
                img_np, pad_info = pad_to_divisible(img_np, 32)
                mask_np, _ = pad_to_divisible(mask_np, 32)
                padded_images.append(to_tensor(img_np))
                padded_masks.append(mask_to_tensor(mask_np))
                pad_infos.append(pad_info)
            batch_images = torch.stack(padded_images).to(device)
            batch_masks = torch.stack(padded_masks).to(device)

            logits = model(batch_images)
            loss = bce(logits, batch_masks) + dice(logits, batch_masks)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        epoch_loss /= len(train_ds)

        # Validation
        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch}/{cfg.epochs} [val]")
            for images, masks, _ in pbar:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                padded_images = []
                padded_masks = []
                for i in range(images.shape[0]):
                    img_np = (images[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    mask_np = (masks[i].squeeze().cpu().numpy() * 255).astype(np.uint8)
                    img_np, _ = pad_to_divisible(img_np, 32)
                    mask_np, _ = pad_to_divisible(mask_np, 32)
                    padded_images.append(to_tensor(img_np))
                    padded_masks.append(mask_to_tensor(mask_np))
                batch_images = torch.stack(padded_images).to(device)
                batch_masks = torch.stack(padded_masks).to(device)

                logits = model(batch_images)
                loss = bce(logits, batch_masks) + dice(logits, batch_masks)
                val_loss += loss.item() * images.size(0)
                val_iou += compute_iou(logits, batch_masks) * images.size(0)
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        val_loss /= len(val_ds)
        val_iou /= len(val_ds)

        print(f"Epoch {epoch}: train_loss={epoch_loss:.4f} val_loss={val_loss:.4f} val_iou={val_iou:.4f}")

        # Save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state": model.state_dict()}, best_ckpt_path)

    print(f"Training complete. Best model saved to: {best_ckpt_path}")
    return best_ckpt_path


# -----------------------------
# Inference utilities
# -----------------------------

def predict_mask(model: nn.Module, image_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        img_padded, pad_info = pad_to_divisible(image_rgb, 32)
        tensor = to_tensor(img_padded).unsqueeze(0).to(device)
        logits = model(tensor)
        pred = tensor_to_mask(logits.squeeze(0).cpu())
        pred = unpad(pred, pad_info)
        return pred


def analyze_components(binary_mask: np.ndarray, min_area: int = 30, circularity_thresh: float = 0.4):
    # binary_mask: HxW uint8 {0,255}
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    results = []
    for label in range(1, num_labels):  # skip background
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[label]
        # Estimate perimeter via contour
        component_mask = (labels == label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = float(cv2.arcLength(contours[0], True)) if contours else 0.0
        circularity = 0.0
        if perimeter > 0.0:
            circularity = float((4.0 * np.pi * area) / (perimeter * perimeter))
        if circularity < circularity_thresh:
            continue
        results.append(
            {
                "label": int(label),
                "area": area,
                "bbox": (x, y, w, h),
                "centroid": (float(cx), float(cy)),
                "circularity": float(circularity),
            }
        )
    return results


def draw_detections(image_rgb: np.ndarray, detections) -> np.ndarray:
    out = image_rgb.copy()
    for det in detections:
        x, y, w, h = det["bbox"]
        cx, cy = det["centroid"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(out, (int(cx), int(cy)), radius=max(2, min(w, h) // 6), color=(255, 0, 0), thickness=2)
    return out


# -----------------------------
# Classical color + shape detection (blue, round)
# -----------------------------

def classical_blue_round_mask(
    image_bgr: np.ndarray,
    hsv_low: Tuple[int, int, int] = (90, 30, 30),
    hsv_high: Tuple[int, int, int] = (140, 255, 255),
    min_area: int = 30,
    circularity_thresh: float = 0.4,
) -> Tuple[np.ndarray, List[dict]]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_low, dtype=np.uint8)
    upper = np.array(hsv_high, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    # Clean up mask
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Filter by components and circularity
    detections = analyze_components(mask, min_area=min_area, circularity_thresh=circularity_thresh)

    refined = np.zeros_like(mask)
    num_labels, labels = cv2.connectedComponents((mask > 0).astype(np.uint8))
    keep_labels = {d["label"] for d in detections}
    for label in keep_labels:
        refined[labels == label] = 255

    return refined, detections


# -----------------------------
# CLI commands
# -----------------------------

def cmd_train(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    cfg = TrainConfig(
        images_dir=Path(args.images_dir),
        masks_dir=Path(args.masks_dir),
        val_split=args.val_split,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        checkpoint_dir=Path(args.checkpoint_dir),
        device=device,
    )
    best = train_model(cfg)
    print(str(best))


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    model = UNet(in_channels=3, base_channels=32)
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(ckpt["model_state"])  # type: ignore[index]
    model.to(device)
    model.eval()
    return model


def cmd_infer(args: argparse.Namespace) -> None:
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "masks")
    ensure_dir(output_dir / "overlays")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.checkpoint is None or not Path(args.checkpoint).exists():
        print("Checkpoint not provided or not found. Falling back to classical blue-round detection.")
        cmd_classical(args)
        return

    model = load_model(Path(args.checkpoint), device)

    rows = ["filename,count"]
    for img_path in tqdm(list_images(images_dir), desc="Infer"):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = predict_mask(model, rgb, device)

        # Post-process: open/close small artifacts
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        detections = analyze_components(mask, min_area=args.min_area, circularity_thresh=args.circularity)
        overlay = draw_detections(rgb, detections)

        cv2.imwrite(str(output_dir / "masks" / img_path.name), mask)
        cv2.imwrite(str(output_dir / "overlays" / img_path.name), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        rows.append(f"{img_path.name},{len(detections)}")

    with open(output_dir / "results.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(rows))
    print(f"Saved outputs to: {output_dir}")


def cmd_classical(args: argparse.Namespace) -> None:
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "masks")
    ensure_dir(output_dir / "overlays")

    hsv_low = tuple(map(int, args.hsv_low.split(",")))  # type: ignore[assignment]
    hsv_high = tuple(map(int, args.hsv_high.split(",")))  # type: ignore[assignment]

    rows = ["filename,count"]
    for img_path in tqdm(list_images(images_dir), desc="Classical detect"):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        mask, detections = classical_blue_round_mask(
            bgr,
            hsv_low=hsv_low,  # type: ignore[arg-type]
            hsv_high=hsv_high,  # type: ignore[arg-type]
            min_area=args.min_area,
            circularity_thresh=args.circularity,
        )
        overlay = draw_detections(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), detections)
        cv2.imwrite(str(output_dir / "masks" / img_path.name), mask)
        cv2.imwrite(str(output_dir / "overlays" / img_path.name), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        rows.append(f"{img_path.name},{len(detections)}")

    with open(output_dir / "results.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(rows))
    print(f"Saved outputs to: {output_dir}")


# -----------------------------
# Argument parsing
# -----------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Positive cell detection (blue, round) via UNet or classical pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Train
    p_train = sub.add_parser("train", help="Train UNet on image/mask pairs")
    p_train.add_argument("--images_dir", type=str, required=True, help="Directory of training images")
    p_train.add_argument("--masks_dir", type=str, required=True, help="Directory of training masks (binary)")
    p_train.add_argument("--val_split", type=float, default=0.1)
    p_train.add_argument("--epochs", type=int, default=30)
    p_train.add_argument("--batch_size", type=int, default=4)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--num_workers", type=int, default=2)
    p_train.add_argument(
        "--checkpoint_dir", type=str, default="runs/positive_cell_detector", help="Where to save checkpoints"
    )
    p_train.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    p_train.set_defaults(func=cmd_train)

    # Infer
    p_infer = sub.add_parser("infer", help="Run model inference on a folder of images")
    p_infer.add_argument("--images_dir", type=str, required=True)
    p_infer.add_argument("--checkpoint", type=str, required=False, help="Path to model checkpoint .pt")
    p_infer.add_argument("--output_dir", type=str, default="outputs")
    p_infer.add_argument("--min_area", type=int, default=30)
    p_infer.add_argument("--circularity", type=float, default=0.4)
    p_infer.add_argument("--cpu", action="store_true")
    p_infer.set_defaults(func=cmd_infer)

    # Classical detection
    p_class = sub.add_parser("classical", help="Classical HSV blue + circularity detection")
    p_class.add_argument("--images_dir", type=str, required=True)
    p_class.add_argument("--output_dir", type=str, default="outputs")
    p_class.add_argument("--hsv_low", type=str, default="90,30,30", help="HSV lower bound e.g. 90,30,30")
    p_class.add_argument("--hsv_high", type=str, default="140,255,255", help="HSV upper bound e.g. 140,255,255")
    p_class.add_argument("--min_area", type=int, default=30)
    p_class.add_argument("--circularity", type=float, default=0.4)
    p_class.set_defaults(func=cmd_classical)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

import argparse
import os
import random
import zipfile

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import BiTemporalChangeDataset
from src.metrics import BCEDiceLoss
from src.model import MultiClassSiameseUNet


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AugmentedBiTemporalDataset(BiTemporalChangeDataset):
    """BiTemporalChangeDataset with paired geometric + photometric augmentations for robustness."""

    def __init__(self, split_dir: str, img_size=(256, 256), augment: bool = False):
        super().__init__(split_dir=split_dir, img_size=img_size, transform=None)
        self.augment = augment

    def __getitem__(self, idx: int):
        filename = self.filenames[idx]
        b_path = os.path.join(self.before_dir, filename)
        a_path = os.path.join(self.after_dir, filename)
        m_path = os.path.join(self.mask_dir, filename)

        before_img = cv2.cvtColor(cv2.imread(b_path), cv2.COLOR_BGR2RGB)
        after_img = cv2.cvtColor(cv2.imread(a_path), cv2.COLOR_BGR2RGB)
        mask_img = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            mask_img = np.zeros(before_img.shape[:2], dtype=np.uint8)
        else:
            _, mask_img = cv2.threshold(mask_img, 127, 1, cv2.THRESH_BINARY)

        if self.img_size:
            if before_img.shape[:2] != tuple(self.img_size):
                before_img = cv2.resize(before_img, self.img_size, interpolation=cv2.INTER_LINEAR)
                after_img = cv2.resize(after_img, self.img_size, interpolation=cv2.INTER_LINEAR)
                mask_img = cv2.resize(mask_img, self.img_size, interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if random.random() < 0.5:
                before_img = np.ascontiguousarray(np.fliplr(before_img))
                after_img = np.ascontiguousarray(np.fliplr(after_img))
                mask_img = np.ascontiguousarray(np.fliplr(mask_img))
            if random.random() < 0.5:
                before_img = np.ascontiguousarray(np.flipud(before_img))
                after_img = np.ascontiguousarray(np.flipud(after_img))
                mask_img = np.ascontiguousarray(np.flipud(mask_img))
            k = random.randint(0, 3)
            if k:
                before_img = np.ascontiguousarray(np.rot90(before_img, k))
                after_img = np.ascontiguousarray(np.rot90(after_img, k))
                mask_img = np.ascontiguousarray(np.rot90(mask_img, k))

            # Mild independent illumination jitter so model stays invariant to lighting shifts
            for arr in (before_img, after_img):
                if random.random() < 0.5:
                    alpha = random.uniform(0.85, 1.15)
                    beta = random.uniform(-18.0, 18.0)
                    arr[:] = np.clip(arr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        before_tensor = torch.from_numpy(before_img).permute(2, 0, 1).float() / 255.0
        after_tensor = torch.from_numpy(after_img).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask_img).unsqueeze(0).float()
        return before_tensor, after_tensor, mask_tensor


def evaluate_loader(model, loader, criterion, device, threshold: float = 0.5):
    model.eval()
    total_loss = 0.0
    tp = fp = tn = fn = 0
    prob_min, prob_max = 1.0, 0.0

    with torch.inference_mode():
        for before, after, masks in loader:
            before, after, masks = before.to(device), after.to(device), masks.to(device)
            logits = model(before, after)
            total_loss += criterion(logits, masks).item()

            probs = torch.sigmoid(logits)
            prob_min = min(prob_min, float(probs.min()))
            prob_max = max(prob_max, float(probs.max()))
            preds = (probs >= threshold).long()
            targets = (masks > 0.5).long()

            tp += int(((preds == 1) & (targets == 1)).sum())
            fp += int(((preds == 1) & (targets == 0)).sum())
            tn += int(((preds == 0) & (targets == 0)).sum())
            fn += int(((preds == 0) & (targets == 1)).sum())

    avg_loss = total_loss / max(1, len(loader))
    change_iou = tp / (tp + fp + fn + 1e-9)
    change_f1 = (2 * tp) / (2 * tp + fp + fn + 1e-9)
    nochange_iou = tn / (tn + fn + fp + 1e-9)
    nochange_f1 = (2 * tn) / (2 * tn + fn + fp + 1e-9)
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    return {
        "loss": avg_loss,
        "change_iou": change_iou,
        "change_f1": change_f1,
        "nochange_iou": nochange_iou,
        "nochange_f1": nochange_f1,
        "miou": 0.5 * (nochange_iou + change_iou),
        "precision": prec,
        "recall": rec,
        "prob_min": prob_min,
        "prob_max": prob_max,
    }


def export_resized_zip(data_dir: str, out_zip: str, img_size: int = 256) -> None:
    """Export a compact resized copy of train/validation/test for fast Colab upload."""
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for split in ("train", "validation", "test"):
            for sub in ("before", "after", "masks"):
                src_dir = os.path.join(data_dir, split, sub)
                if not os.path.exists(src_dir):
                    continue
                interp = cv2.INTER_NEAREST if sub == "masks" else cv2.INTER_AREA
                flag = cv2.IMREAD_GRAYSCALE if sub == "masks" else cv2.IMREAD_COLOR
                for fname in sorted(os.listdir(src_dir)):
                    if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                        continue
                    img = cv2.imread(os.path.join(src_dir, fname), flag)
                    if img is None:
                        continue
                    if img.shape[:2] != (img_size, img_size):
                        img = cv2.resize(img, (img_size, img_size), interpolation=interp)
                    ok, enc = cv2.imencode(".png", img)
                    if ok:
                        arcname = f"dataset_split/{split}/{sub}/{os.path.splitext(fname)[0]}.png"
                        zf.writestr(arcname, enc.tobytes())
    size_mb = os.path.getsize(out_zip) / (1024 ** 2)
    print(f"Exported compact {img_size}x{img_size} dataset to '{out_zip}' ({size_mb:.1f} MB)")


def train_model(args) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware device: {device}", flush=True)

    train_ds = AugmentedBiTemporalDataset(
        os.path.join(args.data_dir, "train"), img_size=(args.img_size, args.img_size), augment=True
    )
    val_ds = AugmentedBiTemporalDataset(
        os.path.join(args.data_dir, "validation"), img_size=(args.img_size, args.img_size), augment=False
    )
    test_ds = AugmentedBiTemporalDataset(
        os.path.join(args.data_dir, "test"), img_size=(args.img_size, args.img_size), augment=False
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Expected train and validation splits in '{args.data_dir}'.")

    print(f"Samples -> train: {len(train_ds)}, validation: {len(val_ds)}, test: {len(test_ds)}", flush=True)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    model = MultiClassSiameseUNet(in_channels=3, num_classes=1).to(device)
    criterion = BCEDiceLoss(bce_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_iou = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for before, after, masks in train_loader:
            before, after, masks = before.to(device, non_blocking=pin), after.to(device, non_blocking=pin), masks.to(device, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(before, after)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader))
        val_m = evaluate_loader(model, val_loader, criterion, device)
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_m['loss']:.4f} | Val Change IoU: {val_m['change_iou']*100:.2f}% | "
            f"Val Change F1: {val_m['change_f1']*100:.2f}% | Val mIoU: {val_m['miou']*100:.2f}%",
            flush=True,
        )

        if val_m["change_iou"] > best_val_iou:
            best_val_iou = val_m["change_iou"]
            torch.save(model.state_dict(), args.output)
            print(f"  --> Saved best checkpoint to '{args.output}' (Val Change IoU: {best_val_iou*100:.2f}%)", flush=True)

    if len(test_ds) > 0 and os.path.exists(args.output):
        model.load_state_dict(torch.load(args.output, map_location=device, weights_only=True))
        test_m = evaluate_loader(model, test_loader, criterion, device)
        print("\n=== HELD-OUT TEST EVALUATION ===", flush=True)
        print(f"Prob range   : [{test_m['prob_min']:.4f}, {test_m['prob_max']:.4f}]", flush=True)
        print(f"NoChange (0) : IoU={test_m['nochange_iou']*100:.2f}% | F1={test_m['nochange_f1']*100:.2f}%", flush=True)
        print(
            f"Change   (1) : IoU={test_m['change_iou']*100:.2f}% | F1={test_m['change_f1']*100:.2f}% "
            f"(P={test_m['precision']*100:.2f}% R={test_m['recall']*100:.2f}%)",
            flush=True,
        )
        print(f"Mean IoU     : {test_m['miou']*100:.2f}%", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train MultiClassSiameseUNet (binary change detector) on LEVIR-CD+")
    parser.add_argument("--data-dir", default="data/dataset_split", help="Root folder containing train/validation/test splits")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="best_siamese_model.pth")
    parser.add_argument("--export-zip", default="", help="If set, export a compact resized zip of the dataset and exit")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.export_zip:
        export_resized_zip(cli_args.data_dir, cli_args.export_zip, img_size=cli_args.img_size)
    else:
        train_model(cli_args)

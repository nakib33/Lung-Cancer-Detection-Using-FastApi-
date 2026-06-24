"""Train EfficientNet-B0 for the IQ-OTH/NCCD lung cancer CT dataset.

Expected dataset layout (as described by the user):

data/
  Test cases/                         # optional, not required for training
  The IQ-OTHNCCD lung cancer dataset/
    The IQ-OTHNCCD lung cancer dataset/
      Bengin cases/                   # original dataset spelling
      Malignant cases/
      Normal cases/

Run:
  python train_model.py --epochs 12 --batch-size 16

Output:
  ml_model/lung_cancer_efficientnet.pth
"""

from __future__ import annotations

import argparse
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from tqdm import tqdm


CLASS_NAMES = ["Benign", "Malignant", "Normal"]
CLASS_ALIASES = {
    "bengin": "Benign",  # dataset typo
    "benign": "Benign",
    "malignant": "Malignant",
    "normal": "Normal",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif"}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LungCancerClassifier(nn.Module):
    def __init__(self, num_classes: int = 3, dropout: float = 0.4, pretrained: bool = True):
        super().__init__()
        try:
            weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.backbone = efficientnet_b0(weights=weights)
        except Exception as exc:
            print(f"Could not load ImageNet weights ({exc}). Training from scratch.")
            self.backbone = efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)

    def embedding(self, x):
        f = self.backbone.features(x)
        f = self.backbone.avgpool(f)
        return torch.flatten(f, 1)


class ImageListDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def normalize_class_name(folder_name: str) -> str | None:
    low = folder_name.lower()
    for key, canonical in CLASS_ALIASES.items():
        if key in low:
            return canonical
    return None


def find_samples(data_root: Path) -> list[tuple[str, int]]:
    samples = []
    for folder in data_root.rglob("*"):
        if not folder.is_dir():
            continue
        cls = normalize_class_name(folder.name)
        if cls is None:
            continue
        label = CLASS_NAMES.index(cls)
        for file in folder.rglob("*"):
            if file.is_file() and file.suffix.lower() in IMG_EXTS:
                samples.append((str(file), label))
    # Deduplicate in case nested matching finds same images twice
    dedup = {}
    for p, y in samples:
        dedup[p] = y
    samples = list(dedup.items())
    if not samples:
        raise FileNotFoundError(
            "No labelled lung CT images found. Put the Kaggle dataset inside data/ as described in README.md."
        )
    return samples


def make_loaders(samples, img_size, batch_size, workers, seed):
    labels = [y for _, y in samples]
    train_val, test = train_test_split(samples, test_size=0.15, random_state=seed, stratify=labels)
    train_labels = [y for _, y in train_val]
    train, val = train_test_split(train_val, test_size=0.1765, random_state=seed, stratify=train_labels)  # ~15% total

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.Resize((img_size + 24, img_size + 24)),
        transforms.RandomResizedCrop(img_size, scale=(0.78, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.12, contrast=0.18),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), ratio=(0.3, 3.3)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    counts = Counter(y for _, y in train)
    sample_weights = [1.0 / counts[y] for _, y in train]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(ImageListDataset(train, train_tf), batch_size=batch_size, sampler=sampler, num_workers=workers)
    val_loader = DataLoader(ImageListDataset(val, eval_tf), batch_size=batch_size, shuffle=False, num_workers=workers)
    test_loader = DataLoader(ImageListDataset(test, eval_tf), batch_size=batch_size, shuffle=False, num_workers=workers)
    return train_loader, val_loader, test_loader, train, val, test, mean, std


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0
    all_y, all_pred = [], []
    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * x.size(0)
        pred = logits.argmax(1)
        correct += int((pred == y).sum().item())
        total += x.size(0)
        all_y.extend(y.cpu().tolist())
        all_pred.extend(pred.cpu().tolist())
    return total_loss / max(total, 1), correct / max(total, 1), all_y, all_pred


@torch.no_grad()
def compute_centroids_and_threshold(model, loader, device):
    model.eval()
    by_class = defaultdict(list)
    for x, y in tqdm(loader, desc="Computing OOD centroids", leave=False):
        x = x.to(device)
        emb = torch.nn.functional.normalize(model.embedding(x), dim=1).cpu()
        for e, label in zip(emb, y):
            by_class[int(label)].append(e)

    centroids = {}
    distances = []
    for label, vectors in by_class.items():
        mat = torch.stack(vectors)
        centroid = torch.nn.functional.normalize(mat.mean(dim=0), dim=0)
        centroids[CLASS_NAMES[label]] = centroid.numpy().tolist()
        distances.extend(torch.norm(mat - centroid, dim=1).numpy().tolist())
    threshold = float(np.percentile(distances, 97.5) * 1.15) if distances else None
    return centroids, threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data", help="Dataset root folder")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="ml_model/lung_cancer_efficientnet.pth")
    args = parser.parse_args()

    seed_everything(args.seed)
    samples = find_samples(Path(args.data))
    print(f"Found {len(samples)} images:", {CLASS_NAMES[k]: v for k, v in Counter(y for _, y in samples).items()})

    train_loader, val_loader, test_loader, train_samples, _, _, mean, std = make_loaders(
        samples, args.img_size, args.batch_size, args.workers, args.seed
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    model = LungCancerClassifier(num_classes=len(CLASS_NAMES), pretrained=True).to(device)

    # Freeze backbone for first few epochs, then fine-tune all layers.
    for p in model.backbone.features.parameters():
        p.requires_grad = False

    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        if epoch == max(3, args.epochs // 3):
            print("Unfreezing EfficientNet backbone for fine-tuning...")
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr / 3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - epoch + 1))

        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc, y_true, y_pred = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_acc, y_true, y_pred = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
    print("\nTest accuracy:", round(test_acc, 4))
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))

    centroid_loader = DataLoader(
        ImageListDataset(train_samples, transforms.Compose([
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )
    centroids, threshold = compute_centroids_and_threshold(model, centroid_loader, device)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "class_names": CLASS_NAMES,
        "num_classes": len(CLASS_NAMES),
        "img_size": args.img_size,
        "imagenet_mean": mean,
        "imagenet_std": std,
        "val_accuracy": best_acc,
        "test_accuracy": test_acc,
        "feature_centroids": centroids,
        "ood_distance_threshold": threshold,
    }, out)
    print(f"Saved model to {out}")
    print(f"OOD feature-distance threshold: {threshold}")


if __name__ == "__main__":
    main()

import os
import sys
import time
import copy
import math
from typing import Tuple, List

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader, ConcatDataset, Subset
from torchvision import datasets, transforms

# ============================================================
# PROJECT ROOT + DEVICE
# ============================================================
PROJECT_ROOT = r"D:\DR_Hybrid_CNN_Project_final2"
sys.path.append(PROJECT_ROOT)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\n" + "=" * 70)
print("🔥 STAGE 1 - CUSTOM RESNET + ATTENTION (PyTorch)")
print("=" * 70)
print(f"Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print("=" * 70 + "\n")

# ============================================================
# PATHS (STAGE 1)
# ============================================================
PREPROCESSED_DIR = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 1\PRE PROCESSED DATA"
CYCLEGAN_DIR     = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 1\CYCLEGAN_GENERATED"
MODEL_SAVE_DIR   = r"D:\DR_Hybrid_CNN_Project_final2\models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
BEST_MODEL_PATH  = os.path.join(MODEL_SAVE_DIR, "stage1_best_cnn.pth")

# ============================================================
# HYPERPARAMETERS
# ============================================================
IMG_SIZE   = (224, 224)
NUM_EPOCHS = 50
BATCH_SIZE = 48          # safe default for RTX 4050; change if needed
INITIAL_LR = 1e-3
VAL_SPLIT  = 0.2
PATIENCE   = 10          # for early stopping


# ============================================================
# DATA TRANSFORMS  (similar to TF code)
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomRotation(90),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
])


def build_dataloaders() -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Creates DataLoaders that combine:
      - STAGE 1 / PRE PROCESSED DATA
      - STAGE 1 / CYCLEGAN_GENERATED
    Both must have same class subfolder names.
    """

    print("📂 Building datasets...")

    # ImageFolder automatically maps class_name -> label index
    pre_ds = datasets.ImageFolder(PREPROCESSED_DIR, transform=train_transform)
    cyc_ds = datasets.ImageFolder(CYCLEGAN_DIR,     transform=train_transform)

    # sanity check: class order must match
    if pre_ds.classes != cyc_ds.classes:
        raise RuntimeError(
            f"Class mismatch between PRE PROCESSED and CYCLEGAN dirs:\n"
            f"PRE : {pre_ds.classes}\n"
            f"CYC : {cyc_ds.classes}"
        )

    classes = pre_ds.classes
    num_classes = len(classes)
    print(f"✅ Found {num_classes} classes: {classes}")
    print(f"   PRE PROCESSED images : {len(pre_ds)}")
    print(f"   CYCLEGAN images      : {len(cyc_ds)}")

    # Combine both datasets -> bigger training set
    full_dataset = ConcatDataset([pre_ds, cyc_ds])
    total_samples = len(full_dataset)
    print(f"   TOTAL combined images: {total_samples}")

    # Random train/val split
    indices = torch.randperm(total_samples).tolist()
    val_size = int(VAL_SPLIT * total_samples)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_subset = Subset(full_dataset, train_indices)
    val_subset   = Subset(full_dataset, val_indices)

    print(f"\n🧪 Train samples : {len(train_subset)}")
    print(f"🔍 Val samples   : {len(val_subset)}\n")

    # DataLoaders
    num_workers = 4 if os.name != "nt" else 2  # Windows safer with fewer workers

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
    )

    return train_loader, val_loader, classes


# ============================================================
# MODEL DEFINITIONS  (same ideas as TF model)
# ============================================================
class DepthwiseSeparableConv(nn.Module):
    """Depthwise-Separable Conv similar to SeparableConv2D in Keras."""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return x


class ChannelAttention(nn.Module):
    """Channel Attention like in your TF code."""
    def __init__(self, in_planes, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // reduction, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_planes // reduction, in_planes, 1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return x * y


class SpatialAttention(nn.Module):
    """Spatial Attention similar to TF spatial_attention."""
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: [B, C, H, W]
        avg_out = torch.mean(x, dim=1, keepdim=True)      # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)    # [B, 1, H, W]

        x_cat = torch.cat([avg_out, max_out], dim=1)      # [B, 2, H, W]
        attn = self.conv(x_cat)                           # [B, 1, H, W]
        attn = self.sigmoid(attn)                         # [B, 1, H, W]

        return x * attn                                   # [B, C, H, W]


class ResidualBlock(nn.Module):
    """Residual block with depthwise-separable conv + channel + spatial attention."""
    def __init__(self, in_ch, out_ch, stride=1, use_attention=True):
        super().__init__()
        self.use_attention = use_attention

        self.conv1 = DepthwiseSeparableConv(in_ch, out_ch, kernel_size=3,
                                            stride=stride, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = DepthwiseSeparableConv(out_ch, out_ch, kernel_size=3,
                                            stride=1, padding=1)

        if use_attention:
            self.ca = ChannelAttention(out_ch)
            self.sa = SpatialAttention()

        # Match dimensions for shortcut if needed
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

        self.dropout = nn.Dropout2d(p=0.25)

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)

        if self.use_attention:
            out = self.ca(out)
            out = self.sa(out)

        out += identity
        out = self.relu(out)
        out = self.dropout(out)
        return out


class CustomResNetAttention(nn.Module):
    """Rough PyTorch version of your TF CustomResNetAttention."""
    def __init__(self, num_classes: int):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # Residual stages
        self.layer1 = nn.Sequential(
            ResidualBlock(64, 64, stride=1, use_attention=True),
            ResidualBlock(64, 64, stride=1, use_attention=True),
        )

        self.layer2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2, use_attention=True),
            ResidualBlock(128, 128, stride=1, use_attention=True),
            ResidualBlock(128, 128, stride=1, use_attention=True),
        )

        self.layer3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2, use_attention=True),
            ResidualBlock(256, 256, stride=1, use_attention=True),
            ResidualBlock(256, 256, stride=1, use_attention=True),
        )

        self.layer4 = nn.Sequential(
            ResidualBlock(256, 512, stride=2, use_attention=True),
            ResidualBlock(512, 512, stride=1, use_attention=True),
            ResidualBlock(512, 512, stride=1, use_attention=True),
        )

        self.layer5 = nn.Sequential(
            ResidualBlock(512, 512, stride=2, use_attention=True),
            ResidualBlock(512, 512, stride=1, use_attention=True),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),

            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)

        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ============================================================
# TRAINING + VALIDATION LOOPS
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for i, (images, labels) in enumerate(loader):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        with autocast(enabled=(DEVICE.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()

        if (i + 1) % 20 == 0 or (i + 1) == len(loader):
            print(f"  [Train] Epoch {epoch} | Step {i+1}/{len(loader)} "
                  f"| Loss: {loss.item():.4f}")

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, loader, criterion, epoch):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            with autocast(enabled=(DEVICE.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    print(f"  [Val]   Epoch {epoch} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")
    return epoch_loss, epoch_acc


# ============================================================
# MAIN TRAINING DRIVER
# ============================================================
def main():
    train_loader, val_loader, classes = build_dataloaders()
    num_classes = len(classes)

    print("\n" + "=" * 70)
    print("🧠 BUILDING MODEL (CustomResNetAttention)")
    print("=" * 70)

    model = CustomResNetAttention(num_classes=num_classes).to(DEVICE)

    # Count params
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print(model)
    print("=" * 70 + "\n")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-7
)

    scaler = GradScaler(enabled=(DEVICE.type == "cuda"))

    best_val_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    print("=" * 70)
    print("🚀 STARTING TRAINING (Stage 1 + CycleGAN data)")
    print("=" * 70)
    print(f"Max epochs   : {NUM_EPOCHS}")
    print(f"Batch size   : {BATCH_SIZE}")
    print(f"Classes      : {classes}")
    print("=" * 70 + "\n")

    for epoch in range(1, NUM_EPOCHS + 1):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, epoch
        )
        val_loss, val_acc = validate(model, val_loader, criterion, epoch)

        scheduler.step(val_loss)

        elapsed = time.time() - start_time
        print(f"Epoch {epoch} summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")
        print(f"  Time per epoch: {elapsed:.1f} sec")
        print("-" * 70)

        # Early stopping + best model save
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(best_model_wts, BEST_MODEL_PATH)
            print(f"✅ New best model saved! Val Acc: {best_val_acc:.4f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"⚠ No improvement for {epochs_no_improve} epoch(s).")

        if epochs_no_improve >= PATIENCE:
            print("\n⏹ Early stopping triggered.")
            break

    print("\n" + "=" * 70)
    print("🏁 TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved at     : {BEST_MODEL_PATH}")
    print("=" * 70 + "\n")


# ============================================================
# WINDOWS ENTRY POINT (required for num_workers > 0)
# ============================================================
if __name__ == "__main__":
    main()


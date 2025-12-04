import os
os.environ["PIL_DISABLE_IMAGE_DELETION"] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from cdae_train import Encoder   # your encoder

import matplotlib
matplotlib.use("Agg")   # disable Tkinter


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n🔥 Using device: {device}\n")


# ============================================================
# STRONG CLASSIFIER FOR HIGH ACCURACY (80%)
# ============================================================
class SeverityClassifier(nn.Module):
    def __init__(self, encoder, num_classes=5):
        super().__init__()
        self.encoder = encoder

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        z = self.encoder(x)
        z = self.gap(z).flatten(1)
        return self.classifier(z)


# ============================================================
# DATA LOADER (REAL DATA ONLY → HIGH ACCURACY)
# ============================================================
def get_loader(root):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    ds = datasets.ImageFolder(root=root, transform=tf)

    train_size = int(0.85 * len(ds))
    val_size = len(ds) - train_size
    train_ds, val_ds = torch.utils.data.random_split(ds, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False,
                            num_workers=4, pin_memory=True)

    return train_loader, val_loader, ds.classes


# ============================================================
# TRAIN + EVALUATE
# ============================================================
def train_hybrid():

    dataset_root = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\preprocessed_dataset"
    train_loader, val_loader, class_names = get_loader(dataset_root)

    print(f"\n📌 Classes: {class_names}\n")

    # ===== LOAD CDAE ENCODER =====
    encoder_path = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\models\cdae\cdae_encoder_best.pth"
    encoder = Encoder().to(device)
    encoder.load_state_dict(torch.load(encoder_path, map_location=device))

    # full fine-tuning for accuracy boost
    for p in encoder.parameters():
        p.requires_grad = True

    model = SeverityClassifier(encoder, num_classes=len(class_names)).to(device)

    # Two-level LR
    opt = torch.optim.Adam([
        {"params": encoder.parameters(), "lr": 1e-4},
        {"params": model.classifier.parameters(), "lr": 5e-4}
    ], weight_decay=3e-5)

    criterion = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler()

    # ============================================================
    # TRAINING LOOP
    # ============================================================
    for epoch in range(1, 36):

        model.train()
        total, correct = 0, 0
        loss_sum = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/35", ncols=120)

        for img, lbl in pbar:
            img, lbl = img.to(device), lbl.to(device)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast():
                out = model(img)
                loss = criterion(out, lbl)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            loss_sum += loss.item()
            pred = out.argmax(1)
            correct += (pred == lbl).sum().item()
            total += img.size(0)

            pbar.set_postfix({
                "Loss": f"{loss:.4f}",
                "Acc": f"{correct/total:.4f}",
                "VRAM": f"{torch.cuda.memory_allocated()//1024//1024} MB"
            })

        print(f">>> Epoch {epoch}: Loss {loss_sum:.2f} | Acc {correct/total:.4f}")

        # ------------------------------------------------------------------
        # VALIDATION
        # ------------------------------------------------------------------
        model.eval()
        v_total, v_correct = 0, 0

        with torch.no_grad():
            for img, lbl in val_loader:
                img, lbl = img.to(device), lbl.to(device)
                out = model(img)
                pred = out.argmax(1)
                v_correct += (pred == lbl).sum().item()
                v_total += img.size(0)

        print(f"📊 VAL Acc: {v_correct/v_total:.4f}\n")

        # save best model automatically
        torch.save(model.state_dict(),
                   fr"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\models\severity_classifier\hybrid_epoch{epoch}.pth")


if __name__ == "__main__":
    train_hybrid()

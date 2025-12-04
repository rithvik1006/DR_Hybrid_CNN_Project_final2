import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image

torch.backends.cudnn.benchmark = True

# ===============================================================
#   ENHANCED RESIDUAL BLOCK
# ===============================================================
class EnhancedResidualBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

        self.short = nn.Sequential()
        if in_c != out_c or stride != 1:
            self.short = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.short(x)
        return F.relu(out)


# ===============================================================
#   PATCH EMBEDDING (embed_dim = 192)
# ===============================================================
class EnhancedPatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=192):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(3, embed_dim, patch_size, patch_size)

    def forward(self, x):
        x = self.proj(x)         # (B,192,14,14)
        x = x.flatten(2)         # (B,192,196)
        return x.transpose(1, 2) # (B,196,192)


# ===============================================================
#   MULTI-HEAD TRANSFORMER BLOCK
# ===============================================================
class EnhancedTransformerBlock(nn.Module):
    def __init__(self, embed_dim=192, heads=4, mlp_ratio=4):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, heads, batch_first=True)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(embed_dim * mlp_ratio, embed_dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


# ===============================================================
#   FINAL PRODUCTION MODEL
# ===============================================================
class OptimizedResViTFusionModel(nn.Module):
    def __init__(self, num_classes=5, embed_dim=192):
        super().__init__()

        # CNN backbone
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(3, 2, 1)
        )

        # FIXED: ensure channels = 64 → 64 → 128 → 256 → 512
        self.layer1 = EnhancedResidualBlock(64, 64)           # → 64
        self.layer2 = EnhancedResidualBlock(64, 128, stride=2) # → 128
        self.layer3 = EnhancedResidualBlock(128, 256, stride=2) # → 256  ✔ FIXED
        self.layer4 = EnhancedResidualBlock(256, 512, stride=2) # → 512

        # ---- VIT ----
        self.patch = EnhancedPatchEmbedding(embed_dim=embed_dim)
        patches = self.patch.n_patches

        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, patches + 1, embed_dim))

        self.blocks = nn.ModuleList([
            EnhancedTransformerBlock(embed_dim=embed_dim) for _ in range(4)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # FUSION INPUT SIZE FIXED:
        # x3 = 256
        # x5 = 512
        # vit = 192
        # Total = 960
        self.fusion = nn.Conv2d(960, 256, 1)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):

        # CNN Path
        x1 = self.conv1(x)
        x2 = self.layer1(x1)
        x3 = self.layer2(x2)  # (B,128)
        x3 = self.layer3(x3)  # (B,256)  ✔ FIXED
        x5 = self.layer4(x3)  # (B,512)

        # ViT Path
        p = self.patch(x)
        cls_token = self.cls.expand(p.size(0), -1, -1)
        tokens = torch.cat([cls_token, p], dim=1)
        tokens = tokens + self.pos

        for blk in self.blocks:
            tokens = blk(tokens)

        vit = self.norm(tokens)[:, 0]  # (B,192)
        vit = vit.unsqueeze(-1).unsqueeze(-1).expand(-1, 192, x5.size(2), x5.size(3))

        # Resize x3 to 7×7
        x3 = F.interpolate(x3, (7, 7), mode="bilinear")

        # FUSION
        fusion = torch.cat([x3, x5, vit], dim=1)  # (B,960,7,7)
        fusion = self.fusion(fusion)

        pooled = self.pool(fusion).squeeze()
        return self.fc(pooled)



# ===============================================================
#   DATASET
# ===============================================================
class DRDataset(Dataset):
    def __init__(self, root, transform=None):
        self.paths = []
        self.labels = []
        self.transform = transform

        class_map = {
            "DR_0_normal": 0,
            "DR_1_Mild": 1,
            "DR_2_Moderate": 2,
            "DR_3_Severe": 3,
            "DR_4_Proliferative": 4
        }

        for cls in class_map:
            folder = os.path.join(root, cls)

            for img in os.listdir(folder):
                if img.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.paths.append(os.path.join(folder, img))
                    self.labels.append(class_map[cls])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


# ===============================================================
#   TRAIN LOOP (AMP + channels_last + non_blocking)
# ===============================================================
def train(model, train_loader, val_loader, epochs=30, device="cuda"):

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler()

    best_acc = 0

    model = model.to(device).to(memory_format=torch.channels_last)

    for epoch in range(epochs):

        model.train()
        t0 = time.time()
        train_loss = 0
        correct = 0
        total = 0

        for img, lbl in train_loader:
            img = img.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)

            with torch.cuda.amp.autocast():
                out = model(img)
                loss = criterion(out, lbl)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            train_loss += loss.item()
            _, pred = out.max(1)
            total += lbl.size(0)
            correct += pred.eq(lbl).sum().item()

        train_acc = 100 * correct / total
        train_loss /= len(train_loader)

        # ------------------ VALIDATION -----------------------
        model.eval()
        correct = 0
        total = 0
        val_loss = 0

        with torch.no_grad():
            for img, lbl in val_loader:
                img = img.to(device, non_blocking=True)
                lbl = lbl.to(device, non_blocking=True)

                out = model(img)
                loss = criterion(out, lbl)

                val_loss += loss.item()
                _, pred = out.max(1)
                total += lbl.size(0)
                correct += pred.eq(lbl).sum().item()

        val_acc = 100 * correct / total
        val_loss /= len(val_loader)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_resvit.pth")
            print(f"🔥 Saved Best Model (Val Acc: {val_acc:.2f}%)")

        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"Time: {time.time()-t0:.2f} sec")
        print("----------------------------------------")


# ===============================================================
#   MAIN
# ===============================================================
if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device)

    dataset_path = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\preprocessed_dataset"

    t_train = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor()
    ])

    t_val = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

    full = DRDataset(dataset_path, transform=t_train)

    train_size = int(0.8 * len(full))
    val_size = len(full) - train_size

    train_set, val_set = torch.utils.data.random_split(full, [train_size, val_size])

    train_loader = DataLoader(
        train_set, batch_size=16, shuffle=True,
        num_workers=4, pin_memory=True
    )

    val_loader = DataLoader(
        val_set, batch_size=16, shuffle=False,
        num_workers=4, pin_memory=True
    )

    model = OptimizedResViTFusionModel(num_classes=5)

    print("Trainable Params:", sum(p.numel() for p in model.parameters()))

    train(model, train_loader, val_loader, epochs=30, device=device)

import os
import torch
import torch.nn as nn
import numpy as np
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn.functional as F


# ============================================================
#  MAKE RESULTS FOLDER
# ============================================================
SAVE_DIR = "resvit_evaluation_results"
os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
#  RESVIT MODEL  (full model copied inside file)
# ============================================================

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


class EnhancedPatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=192):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(3, embed_dim, patch_size, patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        return x.transpose(1, 2)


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


class OptimizedResViTFusionModel(nn.Module):
    def __init__(self, num_classes=5, embed_dim=192):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(3, 2, 1)
        )

        self.layer1 = EnhancedResidualBlock(64, 64)
        self.layer2 = EnhancedResidualBlock(64, 128, stride=2)
        self.layer3 = EnhancedResidualBlock(128, 256, stride=2)
        self.layer4 = EnhancedResidualBlock(256, 512, stride=2)

        self.patch = EnhancedPatchEmbedding(embed_dim=embed_dim)
        patches = self.patch.n_patches

        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, patches + 1, embed_dim))

        self.blocks = nn.ModuleList([
            EnhancedTransformerBlock(embed_dim=embed_dim) for _ in range(4)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        self.fusion = nn.Conv2d(960, 256, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.layer1(x1)
        x3 = self.layer2(x2)
        x3 = self.layer3(x3)
        x5 = self.layer4(x3)

        p = self.patch(x)
        cls_token = self.cls.expand(p.size(0), -1, -1)
        tokens = torch.cat([cls_token, p], dim=1)
        tokens = tokens + self.pos

        for blk in self.blocks:
            tokens = blk(tokens)

        vit = self.norm(tokens)[:, 0]
        vit = vit.unsqueeze(-1).unsqueeze(-1).expand(-1, 192, x5.size(2), x5.size(3))

        x3 = F.interpolate(x3, (7, 7), mode="bilinear")

        fusion = torch.cat([x3, x5, vit], dim=1)
        fusion = self.fusion(fusion)

        pooled = self.pool(fusion).squeeze()
        return self.fc(pooled)


# ============================================================
#  DATASET
# ============================================================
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


# ============================================================
#  PLOTS
# ============================================================
def save_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["0","1","2","3","4"],
                yticklabels=["0","1","2","3","4"])
    plt.title("ResViT Confusion Matrix")
    plt.savefig(f"{SAVE_DIR}/confusion_matrix.png", dpi=300)
    plt.close()


def save_roc_curve(y_true, y_probs):
    y_true = np.array(y_true)
    plt.figure(figsize=(8,6))

    for cls in range(5):
        fpr, tpr, _ = roc_curve(y_true == cls, y_probs[:, cls])
        auc = roc_auc_score(y_true == cls, y_probs[:, cls])
        plt.plot(fpr, tpr, label=f"Class {cls} (AUC={auc:.2f})")

    plt.plot([0,1], [0,1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - All Classes")
    plt.legend()
    plt.savefig(f"{SAVE_DIR}/roc_curve.png", dpi=300)
    plt.close()


def save_metrics_table(report_dict):
    df = pd.DataFrame(report_dict).transpose()
    df.to_csv(f"{SAVE_DIR}/classification_report.csv")

    plt.figure(figsize=(10,4))
    sns.heatmap(df.iloc[:-3, :3], annot=True, cmap="viridis", fmt=".2f")
    plt.title("Precision / Recall / F1-score Table")
    plt.savefig(f"{SAVE_DIR}/metrics_summary.png", dpi=300)
    plt.close()


# ============================================================
#  MAIN EVALUATION
# ============================================================
if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = OptimizedResViTFusionModel()
    model.load_state_dict(torch.load("best_resvit.pth", map_location=device))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

    dataset_path = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\preprocessed_dataset"
    valset = DRDataset(dataset_path, transform=transform)
    loader = DataLoader(valset, batch_size=32, shuffle=False)

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for img, lbl in loader:
            img = img.to(device)
            out = model(img)
            probs = torch.softmax(out, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(torch.argmax(probs, 1).cpu().numpy())
            all_labels.extend(lbl.numpy())

    # Save Confusion Matrix
    save_confusion_matrix(all_labels, all_preds)

    # Save ROC curve
    save_roc_curve(all_labels, np.array(all_probs))

    # Classification Report (table)
    report = classification_report(
        all_labels, 
        all_preds,
        target_names=["Normal","Mild","Moderate","Severe","Proliferative"],
        output_dict=True
    )
    save_metrics_table(report)

    # Save accuracy text
    acc = (np.array(all_labels) == np.array(all_preds)).mean() * 100
    with open(f"{SAVE_DIR}/final_accuracy.txt", "w") as f:
        f.write(f"Final Accuracy: {acc:.2f}%")

    print("\n🔥 All evaluation results saved to:", SAVE_DIR)
    print(f"🔥 FINAL ACCURACY = {acc:.2f}%")

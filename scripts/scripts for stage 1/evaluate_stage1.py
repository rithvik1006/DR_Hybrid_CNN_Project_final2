import os
import torch
import numpy as np
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
import matplotlib.pyplot as plt
from train import CustomResNetAttention

# ============================================
# PATHS
# ============================================

MODEL_PATH = r"D:\DR_Hybrid_CNN_Project_final2\models\stage1_best_cnn.pth"
DATASET_DIR = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 1\PRE PROCESSED DATA"
SAVE_DIR = r"D:\DR_Hybrid_CNN_Project_final2\evaluation_results"
os.makedirs(SAVE_DIR, exist_ok=True)

CLASS_NAMES = ["catract", "diabetic_retinopathy", "glaucoma", "normal"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n🔥 Using Device: {DEVICE}")
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================
# LOAD MODEL
# ============================================
model = CustomResNetAttention(num_classes=4)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

print("\n🔥 Model Loaded Successfully\n")


# ============================================
# DATA LOADER
# ============================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(DATASET_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

print(f"📂 Loaded {len(dataset)} evaluation images")


# ============================================
# EVALUATE
# ============================================

all_labels = []
all_preds = []
all_probs = []

with torch.no_grad():
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(imgs)
        probs = F.softmax(outputs, dim=1)

        preds = outputs.argmax(1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())


# ============================================
# CONFUSION MATRIX (IMAGE)
# ============================================

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks(np.arange(len(CLASS_NAMES)), CLASS_NAMES, rotation=45)
plt.yticks(np.arange(len(CLASS_NAMES)), CLASS_NAMES)

for i in range(len(cm)):
    for j in range(len(cm[i])):
        plt.text(j, i, cm[i][j], ha="center", va="center", color="black")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

print("📊 Saved confusion matrix")


# ============================================
# ROC CURVE (IMAGE)
# ============================================

all_labels_np = np.array(all_labels)
all_probs_np = np.array(all_probs)

plt.figure(figsize=(8, 6))

for i in range(4):
    fpr, tpr, _ = roc_curve(all_labels_np == i, all_probs_np[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{CLASS_NAMES[i]} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Stage 1)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "roc_curve.png"), dpi=300)
plt.close()

print("📈 Saved ROC curve")


# ============================================
# CLASSIFICATION REPORT (TEXT FILE)
# ============================================

report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES)

with open(os.path.join(SAVE_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

print("\n📄 Classification Report:")
print(report)

print("\n✅ Evaluation Complete!")
print(f"📁 Images saved in: {SAVE_DIR}")

import os
import sys
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import sys
sys.path.append(r"D:\DR_Hybrid_CNN_Project_final2\scripts\scripts for stage 1")
from train import CustomResNetAttention


# Add main project folder
sys.path.append(r"D:\DR_Hybrid_CNN_Project_final2")

# Add scripts folder
sys.path.append(r"D:\DR_Hybrid_CNN_Project_final2\scripts")

# Add stage 1 scripts folder (train.py is here)
sys.path.append(r"D:\DR_Hybrid_CNN_Project_final2\scripts\scripts for stage 1")

from train import CustomResNetAttention


# ---------------------------------------------------------
# MODEL + CLASSES
# ---------------------------------------------------------
MODEL_PATH = r"D:\DR_Hybrid_CNN_Project_final2\models\stage1_best_cnn.pth"

CLASS_NAMES = ["catract", "diabetic_retinopathy", "glaucoma", "normal"]

# ---------------------------------------------------------
# DEVICE
# ---------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------
def load_model():
    model = CustomResNetAttention(num_classes=len(CLASS_NAMES))
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    print("\n✅ Model loaded successfully!\n")
    return model

# ---------------------------------------------------------
# IMAGE PREPROCESSING
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict_fundus(image_path):
    if not os.path.exists(image_path):
        print("❌ ERROR: File not found — check the image path")
        return

    model = load_model()

    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_index = torch.argmax(probs).item()

    pred_class = CLASS_NAMES[pred_index]

    print("\n =====================================")
    print(" 🔍 Prediction Results")
    print(" =====================================")
    for cls, p in zip(CLASS_NAMES, probs):
        print(f"{cls:25s} : {p*100:.2f}%")

    print("\n🟢 FINAL PREDICTION:", pred_class.upper())
    print(" =====================================\n")

    return pred_class

# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Enter path of fundus image:")
    img_path = input("👉 ")

    predict_fundus(img_path)

import os
import random
import shutil
from PIL import Image, ImageEnhance, ImageOps
import numpy as np
from tqdm import tqdm

# ============================
# PATHS
# ============================
INPUT_PATH  = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Dataset\Preprocessed_Data"
OUTPUT_PATH = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Dataset\Final Dataset"

TARGET_PER_CLASS = 5000
TRAIN_SPLIT = 0.80   # 80%
VAL_SPLIT   = 0.20   # 20%

IMG_SIZE = (224, 224)

# ============================
# AUGMENTATION FUNCTION
# ============================
def augment_image(img):
    # Random flip
    if random.random() > 0.5:
        img = ImageOps.mirror(img)

    # Random rotation
    angle = random.randint(-25, 25)
    img = img.rotate(angle)

    # Color jitter
    enhancer = ImageEnhance.Color(img)
    img = enhancer.enhance(random.uniform(0.7, 1.3))

    # Brightness adjust
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.7, 1.3))

    # Add noise
    arr = np.array(img)
    noise = np.random.normal(0, 8, arr.shape).astype(np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    return img.resize(IMG_SIZE)

# ============================
# CREATE OUTPUT FOLDERS
# ============================
def create_output_folders():
    for sub in ["train", "val"]:
        for cls in ["0", "1", "2", "3", "4"]:
            folder = os.path.join(OUTPUT_PATH, sub, cls)
            os.makedirs(folder, exist_ok=True)

# ============================
# MAIN PROCESS
# ============================
def generate_dataset():
    print("\n==========================================")
    print("🚀 Starting Dataset Generation (5000/class)")
    print("==========================================\n")

    create_output_folders()

    for cls in ["0", "1", "2", "3", "4"]:
        print(f"\n==============================")
        print(f"Processing Class {cls}")
        print(f"==============================")

        cls_input_path = os.path.join(INPUT_PATH, cls)
        images = [os.path.join(cls_input_path, x)
                  for x in os.listdir(cls_input_path)
                  if x.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if len(images) == 0:
            print(f"❌ No images found in class {cls}")
            continue

        print(f"Found {len(images)} real images. Augmenting to 5000...")

        train_target = int(TARGET_PER_CLASS * TRAIN_SPLIT)
        val_target   = TARGET_PER_CLASS - train_target

        train_out = os.path.join(OUTPUT_PATH, "train", cls)
        val_out   = os.path.join(OUTPUT_PATH, "val", cls)

        # Augment and save images
        for i in tqdm(range(TARGET_PER_CLASS), desc=f"Class {cls}"):
            img_path = random.choice(images)
            img = Image.open(img_path).convert("RGB")

            # Augment
            aug_img = augment_image(img)

            # Split
            if i < train_target:
                save_path = os.path.join(train_out, f"{cls}_{i}.jpg")
            else:
                save_path = os.path.join(val_out, f"{cls}_{i}.jpg")

            aug_img.save(save_path)

    print("\n==========================================")
    print("🎉 Dataset Generation Completed Successfully!")
    print("==========================================")

# RUN
if __name__ == "__main__":
    generate_dataset()

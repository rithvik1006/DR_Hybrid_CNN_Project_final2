import os
import sys
import cv2
from glob import glob
from tqdm import tqdm

import torch
from torchvision import transforms

# ======================================================================
# PROJECT ROOT
# ======================================================================
PROJECT_ROOT = r"D:\DR_Hybrid_CNN_Project_final2"
sys.path.append(PROJECT_ROOT)

# ======================================================================
# IMPORT THE CYCLEGAN GENERATOR
# ======================================================================
from models.cyclegan import GeneratorResNet


# ======================================================================
# DEVICE
# ======================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n🚀 Using device: {DEVICE}\n")


# ======================================================================
# IMAGE TRANSFORM
# ======================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((256, 256), antialias=True),
])


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = transform(img).to(DEVICE)
    return tensor.unsqueeze(0)  # shape: [1,3,H,W]


def save_image(tensor, path):
    """Convert tensor -> image and save."""
    tensor = tensor.squeeze(0).detach().cpu()
    img = tensor.permute(1, 2, 0).numpy()  # HWC
    img = (img * 255).clip(0, 255).astype("uint8")
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img)


def list_images_recursive(root):
    exts = ('.jpg', '.jpeg', '.png', '.bmp')
    files = glob(os.path.join(root, "**", "*"), recursive=True)
    return sorted([f for f in files if f.lower().endswith(exts)])


# ======================================================================
# GENERATE FUNCTION
# ======================================================================
def generate_cyclegan(input_dir, model_path, output_dir):
    print("\n===================================================================")
    print("🖼️  CYCLE-GAN IMAGE GENERATION")
    print("===================================================================\n")

    # Load generator
    print("📥 Loading generator model...")
    G = GeneratorResNet().to(DEVICE)
    G.load_state_dict(torch.load(model_path, map_location=DEVICE))
    G.eval()
    print("✔ Model loaded successfully!\n")

    # Collect all Stage-1 files
    all_files = list_images_recursive(input_dir)
    if len(all_files) == 0:
        print(f"❌ No images found inside {input_dir}")
        return

    print(f"📂 Total input images: {len(all_files)}")
    print(f"📁 Output folder: {output_dir}\n")

    os.makedirs(output_dir, exist_ok=True)

    # Generate and save
    for img_path in tqdm(all_files, ncols=100, desc="Generating"):
        img = load_image(img_path)
        if img is None:
            continue

        with torch.no_grad():
            fake = G(img)

        # Save output using same file structure
        rel_path = os.path.relpath(img_path, input_dir)
        save_path = os.path.join(output_dir, rel_path)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        save_image(fake, save_path)

    # Summary
    print("\n===================================================================")
    print("🎉 GENERATION COMPLETE")
    print("===================================================================")
    print(f"🖼️ Images generated: {len(all_files)}")
    print(f"📁 Saved to         : {output_dir}")
    print("===================================================================\n")
    

# ======================================================================
# MAIN BLOCK
# ======================================================================
if __name__ == "__main__":

    INPUT_DIR = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 1\PRE PROCESSED DATA"

    MODEL_PATH = r"D:\DR_Hybrid_CNN_Project_final2\models\CycleGAN\CYCLEGEN_G_AB_epoch2.pth"
    # (Choose G_AB if converting A→B OR G_BA if converting B→A)

    OUTPUT_DIR = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 1\CYCLEGAN_GENERATED"

    generate_cyclegan(INPUT_DIR, MODEL_PATH, OUTPUT_DIR)

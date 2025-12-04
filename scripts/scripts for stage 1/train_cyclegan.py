import os
import sys
import random
import itertools
import cv2
from glob import glob

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms
from tqdm import tqdm

# ============================
# FIXED PROJECT ROOT
# ============================
PROJECT_ROOT = r"D:\DR_Hybrid_CNN_Project_final2"
sys.path.append(PROJECT_ROOT)

# ============================
# IMPORT CYCLEGAN MODULES
# ============================
from models.cyclegan import (
    GeneratorResNet,
    PatchDiscriminator,
    GANLoss,
    init_weights,
)

# ============================
# DEVICE
# ============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {DEVICE}\n")

# ============================
# IMAGE TRANSFORMS
# ============================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((256, 256), antialias=True),
])

def load_image(path: str):
    """Read image from disk and convert to tensor on DEVICE."""
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = transform(img).to(DEVICE)   # [3,H,W]
    return tensor.unsqueeze(0)           # [1,3,H,W]

# ============================
# FIXED RECURSIVE IMAGE LOADER
# ============================
def list_images_recursive(root_dir: str):
    """Recursively find all images inside the folder and subfolders."""
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = []

    for r, d, f in os.walk(root_dir):
        for file in f:
            if file.lower().endswith(exts):
                files.append(os.path.join(r, file))

    return sorted(files)

# ============================
# CYCLE-GAN TRAINING FUNCTION
# ============================
def train_cyclegan(A_dir, B_dir, save_path, epochs: int = 2):

    # Load files recursively
    A_files = list_images_recursive(A_dir)
    B_files = list_images_recursive(B_dir)

    assert len(A_files) > 0, f"❌ Error: No images found in A_dir: {A_dir}"
    assert len(B_files) > 0, f"❌ Error: No images found in B_dir: {B_dir}"

    print(f"📂 Found {len(A_files)} images in A_dir")
    print(f"📂 Found {len(B_files)} images in B_dir\n")

    # Create networks
    G_AB = GeneratorResNet().to(DEVICE)   # A → B
    G_BA = GeneratorResNet().to(DEVICE)   # B → A
    D_A = PatchDiscriminator().to(DEVICE)
    D_B = PatchDiscriminator().to(DEVICE)

    # Initialize weights
    G_AB.apply(init_weights)
    G_BA.apply(init_weights)
    D_A.apply(init_weights)
    D_B.apply(init_weights)

    # Loss functions
    criterion_GAN = GANLoss().to(DEVICE)
    criterion_cycle = nn.L1Loss().to(DEVICE)
    criterion_identity = nn.L1Loss().to(DEVICE)

    # Optimizers
    optimizer_G = torch.optim.Adam(
        itertools.chain(G_AB.parameters(), G_BA.parameters()),
        lr=0.0002,
        betas=(0.5, 0.999),
    )
    optimizer_D_A = torch.optim.Adam(D_A.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D_B = torch.optim.Adam(D_B.parameters(), lr=0.0002, betas=(0.5, 0.999))

    scaler = GradScaler()

    # TRAINING LOOP
    for epoch in range(1, epochs + 1):
        print(f"\n========== Epoch {epoch}/{epochs} ==========")

        random.shuffle(A_files)
        random.shuffle(B_files)

        num_steps = min(len(A_files), len(B_files))
        loop = tqdm(zip(A_files, B_files), total=num_steps, ncols=100)

        for a_path, b_path in loop:

            img_A = load_image(a_path)
            img_B = load_image(b_path)
            if img_A is None or img_B is None:
                continue

            # -----------------------
            # Train Generators
            # -----------------------
            optimizer_G.zero_grad()

            with autocast():
                fake_B = G_AB(img_A)
                fake_A = G_BA(img_B)

                # Identity Loss
                loss_identity_A = criterion_identity(G_BA(img_A), img_A) * 5.0
                loss_identity_B = criterion_identity(G_AB(img_B), img_B) * 5.0

                # GAN Loss
                pred_fake_B = D_B(fake_B)
                pred_fake_A = D_A(fake_A)
                loss_GAN_AB = criterion_GAN(pred_fake_B, True)
                loss_GAN_BA = criterion_GAN(pred_fake_A, True)

                # Cycle Loss
                cycle_A = G_BA(fake_B)
                cycle_B = G_AB(fake_A)

                loss_cycle_A = criterion_cycle(cycle_A, img_A) * 10.0
                loss_cycle_B = criterion_cycle(cycle_B, img_B) * 10.0

                # Total G loss
                loss_G = (
                    loss_identity_A + loss_identity_B +
                    loss_GAN_AB + loss_GAN_BA +
                    loss_cycle_A + loss_cycle_B
                )

            scaler.scale(loss_G).backward()
            scaler.step(optimizer_G)

            # -----------------------
            # Train Discriminator A
            # -----------------------
            optimizer_D_A.zero_grad()

            with autocast():
                pred_real_A = D_A(img_A)
                pred_fake_A = D_A(fake_A.detach())

                loss_D_A = (
                    criterion_GAN(pred_real_A, True) +
                    criterion_GAN(pred_fake_A, False)
                ) * 0.5

            scaler.scale(loss_D_A).backward()
            scaler.step(optimizer_D_A)

            # -----------------------
            # Train Discriminator B
            # -----------------------
            optimizer_D_B.zero_grad()

            with autocast():
                pred_real_B = D_B(img_B)
                pred_fake_B = D_B(fake_B.detach())

                loss_D_B = (
                    criterion_GAN(pred_real_B, True) +
                    criterion_GAN(pred_fake_B, False)
                ) * 0.5

            scaler.scale(loss_D_B).backward()
            scaler.step(optimizer_D_B)

            scaler.update()

            loop.set_postfix({
                "G": f"{loss_G.item():.3f}",
                "D_A": f"{loss_D_A.item():.3f}",
                "D_B": f"{loss_D_B.item():.3f}",
            })

        # Save epoch weights
        torch.save(G_AB.state_dict(), os.path.join(save_path, f"CYCLEGEN_G_AB_epoch{epoch}.pth"))
        torch.save(G_BA.state_dict(), os.path.join(save_path, f"CYCLEGEN_G_BA_epoch{epoch}.pth"))
        print(f"✔ Saved weights for epoch {epoch}")

    # TRAINING SUMMARY
    print("\n" + "=" * 70)
    print("🎉 CYCLE-GAN TRAINING COMPLETED")
    print("=" * 70)
    print(f"📌 Total Epochs      : {epochs}")
    print(f"📌 Images in A_dir   : {len(A_files)}")
    print(f"📌 Images in B_dir   : {len(B_files)}")
    print(f"💾 Weights saved at  : {save_path}")
    print("=" * 70 + "\n")

# ============================
# MAIN EXECUTION
# ============================
if __name__ == "__main__":

    A_dir = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 1\PRE PROCESSED DATA"
    B_dir = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 1\PRE PROCESSED DATA"

    save_path = r"D:\DR_Hybrid_CNN_Project_final2\models\CycleGAN"
    os.makedirs(save_path, exist_ok=True)

    train_cyclegan(A_dir, B_dir, save_path, epochs=2)

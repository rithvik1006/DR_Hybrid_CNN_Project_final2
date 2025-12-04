#!/usr/bin/env python3
"""
STAGE 1 (MODIFIED): HIGH-CLARITY GPU PREPROCESSING + GPU AUGMENTATION

Upgraded retinal-optimized GPU preprocessing pipeline:
    - CLAHE on L-channel (Best for retinal contrast)
    - Gamma correction (brightens underexposed fundus)
    - Unsharp mask (vessel clarity enhancement)
    - Green-channel enhancement (clinical standard)
    - Resize to 224x224 (GPU)

Produces bright, clean, high-contrast retinal images.
"""

import os
import json
import cv2
import numpy as np
from tqdm import tqdm

import torch
import kornia
import kornia.filters as Kfilters
import kornia.geometry.transform as Kgeom
import kornia.augmentation as Kaug

# ==============================================================================
# CONFIGURATION
# ==============================================================================

INPUT_DIR = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 1\DATASET RAW"
OUTPUT_DIR = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 1\PRE PROCESSED DATA"

IMG_SIZE = (224, 224)
JPEG_QUALITY = 95
TARGET_PER_CLASS = 5000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# GPU AUGMENTATION PIPELINE
# ==============================================================================

AUG_PIPELINE = torch.nn.Sequential(
    Kaug.RandomHorizontalFlip(p=0.5),
    Kaug.RandomVerticalFlip(p=0.5),
    Kaug.RandomRotation(degrees=15.0, p=0.8),
    Kaug.RandomResizedCrop(
        size=IMG_SIZE,
        scale=(0.90, 1.10),
        ratio=(0.9, 1.1),
        p=0.8
    ),
    Kaug.RandomBrightness(brightness=(0.9, 1.1), p=0.5),
    Kaug.RandomContrast(contrast=(0.9, 1.1), p=0.5),
).to(DEVICE)

# ==============================================================================
# HIGH-CLARITY GPU PREPROCESSING
# ==============================================================================

def preprocess_gpu_single(img_bgr: np.ndarray) -> np.ndarray:
    """
    High-clarity retinal preprocessing:
        ✔ CLAHE on L-channel
        ✔ Gamma correction
        ✔ Unsharp mask
        ✔ Green-channel boost
        ✔ GPU resize
    """

    # --- STEP 1: BGR → RGB ---
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # --- STEP 2: CLAHE on L-channel ---
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    L = clahe.apply(L)

    lab = cv2.merge([L, A, B])
    img_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # --- STEP 3: Convert to GPU tensor ---
    tensor = (
        torch.from_numpy(img_rgb)
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .to(DEVICE)
    ) / 255.0

    with torch.no_grad():

        # --- STEP 4: Gamma correction ---
        gamma_corrected = torch.clamp(tensor ** 0.85, 0, 1)

        # --- STEP 5: Unsharp mask (vessel clarity) ---
        blur = Kfilters.gaussian_blur2d(
            gamma_corrected, kernel_size=(5, 5), sigma=(1.0, 1.0)
        )
        sharp = torch.clamp(gamma_corrected * 1.5 - blur * 0.5, 0, 1)

        # --- STEP 6: Green channel boost ---
        sharp[:, 1, :, :] = torch.clamp(sharp[:, 1, :, :] * 1.08, 0, 1)

        # --- STEP 7: GPU Resize ---
        out = Kgeom.resize(sharp, list(IMG_SIZE), align_corners=False)

        # Convert back to uint8
        out = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")

    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    return out_bgr

# ==============================================================================
# GPU AUGMENTATION
# ==============================================================================

def augment_on_gpu(base_img_bgr: np.ndarray, n_aug: int):
    img_rgb = cv2.cvtColor(base_img_bgr, cv2.COLOR_BGR2RGB)
    tensor = (
        torch.from_numpy(img_rgb)
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .to(DEVICE)
    ) / 255.0

    AUG_PIPELINE.eval()
    out_list = []

    with torch.no_grad():
        for _ in range(n_aug):
            aug = AUG_PIPELINE(tensor)
            aug = torch.clamp(aug, 0.0, 1.0)
            np_img = (aug.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            out_list.append(cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR))

    return out_list

# ==============================================================================
# PROCESS EACH CLASS
# ==============================================================================

def preprocess_and_augment_class(class_name, input_path, output_path):
    print("\n" + "=" * 70)
    print(f"CLASS: {class_name}")
    print("=" * 70)

    os.makedirs(output_path, exist_ok=True)

    img_files = [
        f for f in os.listdir(input_path)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ]

    num_raw = len(img_files)
    print(f"Found {num_raw} raw images")

    # ---------------------------------------------------
    # STEP 1: GPU PREPROCESSING
    # ---------------------------------------------------
    print("\n[STEP 1] High-clarity GPU preprocessing...")
    for fname in tqdm(img_files, ncols=80, desc="Preprocessing"):
        src = os.path.join(input_path, fname)
        dst = os.path.join(output_path, fname)

        if os.path.exists(dst):
            continue

        img = cv2.imread(src)
        if img is None:
            continue

        processed = preprocess_gpu_single(img)
        cv2.imwrite(dst, processed, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

    # Count processed
    processed_files = [
        f for f in os.listdir(output_path)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ]
    count_now = len(processed_files)
    print(f"\nAfter preprocessing: {count_now}")

    # ---------------------------------------------------
    # STEP 2: GPU AUGMENTATION
    # ---------------------------------------------------
    if count_now >= TARGET_PER_CLASS:
        print("No augmentation needed.")
        return count_now

    extra_needed = TARGET_PER_CLASS - count_now
    print(f"\n[STEP 2] Need {extra_needed} extra augmented images")

    pbar = tqdm(total=extra_needed, ncols=80, desc="Augmenting")
    created = count_now
    aug_idx = 0

    while created < TARGET_PER_CLASS:
        for fname in processed_files:
            if created >= TARGET_PER_CLASS:
                break

            base_path = os.path.join(output_path, fname)
            base_img = cv2.imread(base_path)

            remaining = TARGET_PER_CLASS - created
            n_aug = min(4, remaining)

            aug_imgs = augment_on_gpu(base_img, n_aug)

            stem, _ = os.path.splitext(fname)
            for img_aug in aug_imgs:
                if created >= TARGET_PER_CLASS:
                    break

                aug_name = f"{stem}_aug{aug_idx:05d}.jpg"
                aug_path = os.path.join(output_path, aug_name)
                cv2.imwrite(aug_path, img_aug, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

                created += 1
                aug_idx += 1
                pbar.update(1)

    pbar.close()
    print(f"Final count for {class_name}: {created}")
    return created

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("\n" + "=" * 70)
    print("STAGE 1: HIGH-CLARITY GPU PREPROCESSING + AUGMENTATION")
    print("=" * 70)

    print(f"\nInput dir : {INPUT_DIR}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Using GPU : {DEVICE}")
    print(f"Target per class: {TARGET_PER_CLASS}\n")

    classes = [
        f for f in os.listdir(INPUT_DIR)
        if os.path.isdir(os.path.join(INPUT_DIR, f))
    ]

    summary = {}
    total = 0

    for cls in sorted(classes):
        in_dir = os.path.join(INPUT_DIR, cls)
        out_dir = os.path.join(OUTPUT_DIR, cls)

        final_count = preprocess_and_augment_class(cls, in_dir, out_dir)
        summary[cls] = final_count
        total += final_count

    # Save metadata
    meta_path = os.path.join(OUTPUT_DIR, "stage1_dataset_info_gpu.json")
    with open(meta_path, "w") as f:
        json.dump({
            "image_size": IMG_SIZE,
            "target_per_class": TARGET_PER_CLASS,
            "per_class_count": summary,
            "total_images": total,
            "preprocessing_steps": [
                "CLAHE (L-channel)",
                "Gamma correction (0.85 gamma)",
                "Unsharp mask enhancement",
                "Green-channel enhancement",
                "GPU Resize to 224x224"
            ],
            "augmentation": [
                "Flips, rotation, resized crop, brightness/contrast jitter"
            ]
        }, f, indent=2)

    print("\n" + "=" * 70)
    print("✅ STAGE 1 COMPLETE — High-clarity fundus images ready!")
    print("=" * 70)


if __name__ == "__main__":
    main()

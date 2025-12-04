import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
import glob
from multiprocessing import Pool, cpu_count

class RetinopathyPreprocessor:
    def __init__(self, input_base_path, output_base_path, image_size=(512, 512)):
        self.input_base_path = Path(input_base_path)
        self.output_base_path = Path(output_base_path)
        self.image_size = image_size

        if not self.input_base_path.exists():
            raise FileNotFoundError(f"❌ Input Path Not Found: {self.input_base_path}")

        self.output_base_path.mkdir(parents=True, exist_ok=True)

    def crop_black_borders(self, image, threshold=10):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
            pad = 10
            x = max(0, x - pad)
            y = max(0, y - pad)
            w = min(image.shape[1] - x, w + 2 * pad)
            h = min(image.shape[0] - y, h + 2 * pad)
            return image[y:y + h, x:x + w]
        return image

    def apply_clahe(self, image):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def denoise_image(self, image):
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

    def normalize_image(self, image):
        image = image.astype(np.float32)
        for i in range(3):
            ch = image[:, :, i]
            mn, mx = ch.min(), ch.max()
            if mx > mn:
                image[:, :, i] = (ch - mn) / (mx - mn) * 255.0
        return image.astype(np.uint8)

    def resize_image(self, image):
        return cv2.resize(image, self.image_size, interpolation=cv2.INTER_AREA)

    def process_image(self, args):
        image_path, save_path = args

        try:
            image = cv2.imread(str(image_path))
            if image is None:
                return False

            image = self.crop_black_borders(image)
            image = self.apply_clahe(image)
            image = self.denoise_image(image)
            image = self.normalize_image(image)
            image = self.resize_image(image)

            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), image)

            return True
        except:
            return False


    # ======================================================
    # ⭐⭐ MODIFIED FUNCTION (only change you requested) ⭐⭐
    # ======================================================
    def preprocess_dataset(self):

        class_folders = [f for f in self.input_base_path.iterdir() if f.is_dir()]

        # 🔥 Skip Class 0
        class_folders = [f for f in class_folders if f.name != "0"]

        print("\n===== DATASET BREAKDOWN =====")
        total_before = 0
        for cls in class_folders:
            img_count = len(list(cls.glob("*.*")))
            total_before += img_count
            print(f"Class {cls.name}: {img_count} images")
        print(f"TOTAL IMAGES BEFORE CLEANING: {total_before}")
        print("=================================\n")

        for class_folder in class_folders:

            print(f"\nProcessing class: {class_folder.name}")

            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']:
                image_files.extend(class_folder.glob(ext))
                image_files.extend(class_folder.glob(ext.upper()))

            # Remove duplicates
            image_files = list({f.resolve() for f in image_files})

            print(f"Unique images found: {len(image_files)}")

            tasks = []
            for img in image_files:
                save_path = self.output_base_path / class_folder.name / img.name
                tasks.append((img, save_path))

            # ⚡ MULTIPROCESSING
            with Pool(cpu_count()) as p:
                results = list(tqdm(p.imap(self.process_image, tasks),
                                    total=len(tasks),
                                    desc=f"Class {class_folder.name}"))

            processed = sum(results)
            failed = len(results) - processed

            print(f"✔ Processed: {processed}")
            print(f"❌ Failed: {failed}")

        print("\n===== PREPROCESSING COMPLETE =====")
        print(f"Output saved to: {self.output_base_path}")
        print("====================================")
if __name__ == "__main__":
    INPUT_PATH = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Dataset\Diabetic Retinopathy"
    OUTPUT_PATH = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Dataset\Preprocessed_Data"

    preprocessor = RetinopathyPreprocessor(
        input_base_path=INPUT_PATH,
        output_base_path=OUTPUT_PATH,
        image_size=(512, 512)
    )

    preprocessor.preprocess_dataset()

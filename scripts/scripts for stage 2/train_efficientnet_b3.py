import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import EfficientNetB3
from datetime import datetime
import os
import time
import numpy as np

# ======================================================================
#                       GPU + MIXED PRECISION
# ======================================================================
print("\n================ GPU CHECK ================")

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("🔥 GPU Activated:", gpus)
    except RuntimeError as e:
        print(e)
else:
    print("⚠️ No GPU found. Training will be slow on CPU.")

from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("mixed_float16")
print("✅ Mixed Precision Enabled")
print("===========================================\n")


# ======================================================================
#                        CLEAN EPOCH LOGGER
# ======================================================================
class CleanEpochLogger(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = time.time()
        print(f"\nEpoch {epoch+1}/{self.params['epochs']}")

    def on_epoch_end(self, epoch, logs=None):
        duration = time.time() - self.epoch_start
        clean_logs = {}

        if logs is None:
            logs = {}

        for k, v in logs.items():
            try:
                clean_logs[k] = float(v)
            except Exception:
                try:
                    clean_logs[k] = float(v.numpy())
                except Exception:
                    try:
                        clean_logs[k] = float(v[0])
                    except Exception:
                        clean_logs[k] = 0.0

        msg = (
            f"{duration:.1f}s - "
            f"loss: {clean_logs.get('loss', 0.0):.4f} - "
            f"accuracy: {clean_logs.get('accuracy', 0.0):.4f} - "
            f"val_loss: {clean_logs.get('val_loss', 0.0):.4f} - "
            f"val_accuracy: {clean_logs.get('val_accuracy', 0.0):.4f}"
        )
        print(msg)


# ======================================================================
#                EFFICIENTNET-B3 DR CLASSIFIER MODEL
# ======================================================================
def create_efficientnet_b3_model(input_shape=(224, 224, 3), num_classes=5):
    inputs = layers.Input(shape=input_shape)

    base_model = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs,
        pooling="avg"
    )

    # Start with backbone frozen
    base_model.trainable = False

    x = base_model.output
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    model = Model(inputs, outputs, name="efficientnet_b3_dr")
    return model, base_model


# ======================================================================
#                     TRAIN + VAL GENERATORS
# ======================================================================
def create_data_generators(train_dir, val_dir, batch_size=16, img_size=(224, 224)):

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_gen = ImageDataGenerator(rescale=1.0 / 255.0)

    train = train_gen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
    )

    val = val_gen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return train, val


# ======================================================================
#                        FULL TRAINING LOOP
# ======================================================================
def train_model(data_dir, output_dir, epochs=50, batch_size=16, img_size=(224, 224)):

    os.makedirs(output_dir, exist_ok=True)

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not os.path.exists(val_dir):
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")

    # Generators
    train_gen, val_gen = create_data_generators(train_dir, val_dir, batch_size, img_size)

    print("\n================================================")
    print("CLASS DISTRIBUTION")
    print("================================================")
    print(f"Training Classes: {train_gen.class_indices}")
    print(f"Train Samples: {train_gen.samples}")
    print(f"Val Samples: {val_gen.samples}")
    print("================================================\n")

    num_classes = len(train_gen.class_indices)

    model, base_model = create_efficientnet_b3_model(
        input_shape=img_size + (3,), num_classes=num_classes
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    best_phase1_weights = os.path.join(
        output_dir, f"best_efficientnet_b3_phase1_{timestamp}.weights.h5"
    )
    best_phase2_weights = os.path.join(
        output_dir, f"best_efficientnet_b3_phase2_{timestamp}.weights.h5"
    )
    final_model_path = os.path.join(
        output_dir, f"final_efficientnet_b3_{timestamp}.keras"
    )

    # ------------------------------------------------------------
    # Phase 1: Train only classification head
    # ------------------------------------------------------------
    print("🔥 Phase 1: Training Classification Head...\n")

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    callbacks_phase1 = [
        CleanEpochLogger(),
        ModelCheckpoint(
            best_phase1_weights,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,  # ✅ avoid JSON issues
            mode="max",
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=0,  # keep quiet to avoid weird logging
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    epochs_phase1 = min(20, epochs)

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs_phase1,
        callbacks=callbacks_phase1,
        verbose=0,
    )

    # ------------------------------------------------------------
    # Phase 2: Fine-tune backbone
    # ------------------------------------------------------------
    print("\n🔥 Phase 2: Fine-tuning EfficientNetB3 Backbone...\n")

    base_model.trainable = True

    model.compile(
        optimizer=keras.optimizers.Adam(1e-5),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    callbacks_phase2 = [
        CleanEpochLogger(),
        ModelCheckpoint(
            best_phase2_weights,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,  # ✅ avoid JSON issues
            mode="max",
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-8,
            verbose=0,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    remaining_epochs = max(0, epochs - epochs_phase1)

    if remaining_epochs > 0:
        model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=remaining_epochs,
            callbacks=callbacks_phase2,
            verbose=0,
        )
    else:
        print("⚠️ No epochs left for Phase 2. Skipping fine-tune.")

    print("\n🎉 Training Completed Successfully!")

    # Save final full model (once, at the end)
    model.save(final_model_path)
    print(f"💾 Final model saved → {final_model_path}")

    return model


# ======================================================================
#                                MAIN
# ======================================================================
if __name__ == "__main__":

    DATASET = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Dataset\Final Dataset"
    OUTPUT  = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Models"

    # Quick dataset check (already looks good in your logs)
    print("\n============================================================")
    print("VERIFYING DATASET STRUCTURE")
    print("============================================================")

    for subset_name in ["train", "val"]:
        subset_path = os.path.join(DATASET, subset_name)
        print(f"\n{subset_name.upper()} FOLDER: {subset_path}")
        if os.path.exists(subset_path):
            classes = sorted(
                d for d in os.listdir(subset_path)
                if os.path.isdir(os.path.join(subset_path, d))
            )
            for cls in classes:
                cls_path = os.path.join(subset_path, cls)
                count = len([
                    f for f in os.listdir(cls_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ])
                print(f"  Class {cls}: {count} images")
        else:
            print("  ⚠️ NOT FOUND!")

    print("\n============================================================\n")

    train_model(DATASET, OUTPUT, epochs=50, batch_size=16, img_size=(224, 224))

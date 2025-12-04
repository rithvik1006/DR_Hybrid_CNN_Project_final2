import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, LearningRateScheduler
from datetime import datetime
import os
import time
import numpy as np
from tqdm import tqdm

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

from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("mixed_float16")
print("✅ Mixed Precision enabled")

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
        clean_logs = {k: float(v) for k, v in logs.items()}

        msg = (
            f"{duration:.1f}s - "
            f"loss: {clean_logs['loss']:.4f} - "
            f"accuracy: {clean_logs['accuracy']:.4f} - "
            f"val_loss: {clean_logs['val_loss']:.4f} - "
            f"val_accuracy: {clean_logs['val_accuracy']:.4f}"
        )

        print(msg)


# ======================================================================
#                         AUTOENCODER MODEL
# ======================================================================
def create_autoencoder(input_shape=(224, 224, 3)):

    inputs = layers.Input(shape=input_shape)

    # Encoder
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(x)

    encoded = layers.Conv2D(128, 3, activation='relu', padding='same', name="encoded")(x)

    # Decoder
    x = layers.UpSampling2D()(encoded)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)

    x = layers.UpSampling2D()(x)
    decoded = layers.Conv2D(3, 3, activation='sigmoid', padding='same')(x)

    autoencoder = Model(inputs, decoded, name='autoencoder')
    encoder = Model(inputs, encoded, name='encoder')

    return autoencoder, encoder


# ======================================================================
#            RAW AUTOENCODER GENERATOR (NO LABELS)
# ======================================================================
def get_autoencoder_generator(raw_path, batch_size=16):

    gen = ImageDataGenerator(rescale=1./255)

    raw_gen = gen.flow_from_directory(
        raw_path,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode=None,
        shuffle=True
    )

    return raw_gen


# ======================================================================
#      AUTOENCODER TRAINING WITH TQDM PROGRESS BAR
# ======================================================================
def pretrain_autoencoder_tqdm(ae_gen, output_dir, epochs=5):

    print("\n" + "="*60)
    print("🔥 PRETRAINING AUTOENCODER (UNSUPERVISED)")
    print("="*60)

    autoencoder, encoder = create_autoencoder()

    autoencoder.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss='mse'
    )

    steps = len(ae_gen)

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        pbar = tqdm(total=steps, bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}")

        for step in range(steps):
            batch = next(ae_gen)
            autoencoder.train_on_batch(batch, batch)
            pbar.update(1)

        pbar.close()

    print("\n✅ Autoencoder pretraining complete!")

    # ⭐ SAVE AUTOENCODER WEIGHTS HERE
    ae_path = os.path.join(output_dir, "autoencoder_trained.h5")
    autoencoder.save_weights(ae_path)
    print(f"💾 Autoencoder weights saved → {ae_path}")

    return encoder


# ======================================================================
#               CUSTOM CNN using ENCODER FEATURES
# ======================================================================
def create_custom_cnn_with_autoencoder(input_shape=(224,224,3), num_classes=5, encoder=None):

    inputs = layers.Input(shape=input_shape)

    if encoder is not None:
        x = encoder(inputs)
    else:
        x = inputs

    x = layers.Conv2D(128, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(256, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)

    model = Model(inputs, outputs, name="custom_ae_cnn")

    return model


# ======================================================================
#                     TRAIN + VAL GENERATORS
# ======================================================================
def create_data_generators(train_dir, val_dir, batch_size=16):
    
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    val_gen = ImageDataGenerator(rescale=1./255)

    train = train_gen.flow_from_directory(
        train_dir,
        target_size=(224,224),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )

    val = val_gen.flow_from_directory(
        val_dir,
        target_size=(224,224),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train, val


# ======================================================================
#                        FULL TRAINING LOOP
# ======================================================================
def train_model(data_dir, raw_dir, output_dir, epochs=50, batch_size=16):

    os.makedirs(output_dir, exist_ok=True)

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    # RAW AE generator
    ae_gen = get_autoencoder_generator(raw_dir, batch_size)

    # Train AE
    encoder = pretrain_autoencoder_tqdm(ae_gen, output_dir, epochs=5)

    # Main train/val generators
    train_gen, val_gen = create_data_generators(train_dir, val_dir, batch_size)

    # Build classifier
    model = create_custom_cnn_with_autoencoder((224,224,3), 5, encoder)

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ⭐ BEST MODEL CHECKPOINT
    best_model_path = os.path.join(output_dir, f"best_model_{timestamp}.keras")

    checkpoint = ModelCheckpoint(
        best_model_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )

    print("\n🔥 Starting Main CNN Training...")

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=[CleanEpochLogger(), checkpoint],
        verbose=0
    )

    print("\n🎉 Training Completed Successfully!")

    # ⭐ SAVE FINAL MODEL
    final_model_path = os.path.join(output_dir, f"final_model_{timestamp}.keras")
    model.save(final_model_path)
    print(f"💾 Final model saved → {final_model_path}")

    return model


# ======================================================================
#                               MAIN
# ======================================================================
if __name__ == "__main__":

    FINAL_DATASET = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Dataset\Final Dataset"
    RAW_DATASET   = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Dataset\Preprocessed_Data"
    OUTPUT_DIR    = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Models"

    model = train_model(
        FINAL_DATASET,
        RAW_DATASET,
        OUTPUT_DIR,
        epochs=50,
        batch_size=16
    )

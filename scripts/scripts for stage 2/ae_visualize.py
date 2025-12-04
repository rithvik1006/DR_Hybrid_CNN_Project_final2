import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import matplotlib.pyplot as plt
import numpy as np
import os
import random


# ============================================================
#        AUTOENCODER ARCHITECTURE (same as training)
# ============================================================
def create_autoencoder(input_shape=(224, 224, 3)):

    inputs = keras.Input(shape=input_shape)

    # Encoder
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(x)

    encoded = layers.Conv2D(128, 3, activation='relu', padding='same')(x)

    # Decoder
    x = layers.UpSampling2D()(encoded)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)

    x = layers.UpSampling2D()(x)
    decoded = layers.Conv2D(3, 3, activation='sigmoid', padding='same')(x)

    autoencoder = Model(inputs, decoded, name='autoencoder')

    return autoencoder


# ============================================================
#              LOAD AUTOENCODER WEIGHTS
# ============================================================

AE_WEIGHTS = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Models\autoencoder_trained.h5"

IMAGE_FOLDER = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Dataset\autoencoder data\0"

autoencoder = create_autoencoder()
autoencoder.load_weights(AE_WEIGHTS)

print("✅ Autoencoder loaded successfully.")


# ============================================================
#           PICK RANDOM IMAGES FOR VISUALIZATION
# ============================================================
def load_random_images(folder, count=5):

    files = [f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    selected = random.sample(files, count)

    imgs = []
    for f in selected:
        path = os.path.join(folder, f)
        img = tf.keras.preprocessing.image.load_img(path, target_size=(224, 224))
        img = tf.keras.preprocessing.image.img_to_array(img) / 255.0
        imgs.append(img)

    return np.array(imgs), selected


images, names = load_random_images(IMAGE_FOLDER, count=5)
reconstructed = autoencoder.predict(images)

# ============================================================
#                 PLOT ORIGINAL VS RECONSTRUCTED
# ============================================================
plt.figure(figsize=(15, 8))

for i in range(5):

    # Original
    plt.subplot(2, 5, i + 1)
    plt.imshow(images[i])
    plt.title(f"Original\n{names[i]}")
    plt.axis("off")

    # Reconstructed
    plt.subplot(2, 5, i + 6)
    plt.imshow(reconstructed[i])
    plt.title("Reconstructed")
    plt.axis("off")

plt.tight_layout()
plt.show()

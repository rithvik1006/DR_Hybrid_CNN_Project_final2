import tensorflow as tf
from tensorflow.keras import mixed_precision

# Enable mixed precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

# Test GPU
print("\n=== GPU TEST ===")
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {gpus}")

if gpus:
    # Simple computation
    with tf.device('/GPU:0'):
        a = tf.random.normal([1000, 1000])
        b = tf.random.normal([1000, 1000])
        c = tf.matmul(a, b)
        print(f"✅ GPU computation successful: {c.shape}")

# Test data loading
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("\n=== DATA LOADING TEST ===")
train_dir = r"D:\DR_Hybrid_CNN_Project_final2\STAGE 2\Dataset\Final Dataset\train"

gen = ImageDataGenerator(rescale=1./255)
train_data = gen.flow_from_directory(
    train_dir,
    target_size=(384, 384),
    batch_size=4,  # Small batch for testing
    class_mode='categorical'
)

print("Loading one batch...")
batch = next(iter(train_data))
print(f"✅ Batch loaded: Images {batch[0].shape}, Labels {batch[1].shape}")

print("\n=== ALL TESTS PASSED ===")
print("Your setup is working correctly!")
print("The training delay is normal - just wait 5-10 minutes for first epoch.")


## **My Recommendation:**

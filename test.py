import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0, efficientnet
from tensorflow.keras import layers, models
import os
import time

# =========================
# Configuration
# =========================
input_shape = (224, 224, 3)
weights_file = r"d:\DOWLOAD\APP\VSCODE\DATN\model.h5"
test_folder = r"d:\DOWLOAD\APP\VSCODE\DATN\test"  # Folder containing multiple ECG images
dropout_rate = 0.8

# =========================
# Build full architecture same as training
# =========================
base_model = EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=input_shape,
    pooling='avg'  
)

# With pooling='avg', we can skip GlobalAveragePooling2D
model = tf.keras.Sequential([
    base_model,
    layers.Dense(128, activation='relu'),
    layers.Dropout(dropout_rate),
    layers.Dense(1, activation='sigmoid')
])

# =========================
# Load full weights
# =========================
model.load_weights(weights_file)
print("Full model weights loaded successfully")

# =========================
# Preprocess image same as training (EfficientNet preprocess_input)
# =========================
def preprocess_image(image_path, image_size=224):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_png(img, channels=1)
    img = tf.image.grayscale_to_rgb(img)  # convert 1 channel → 3 channels
    img = tf.image.resize(img, [image_size, image_size])
    img = efficientnet.preprocess_input(img)  # normalize for EfficientNet
    return img

# =========================
# Predict batch of images
# =========================
def predict_ecg_batch(image_paths, image_size=224):
    start_time = time.time()
    probs = []
    labels_pred = []

    # Load all images
    imgs = [preprocess_image(p, image_size) for p in image_paths]
    imgs_array = tf.stack(imgs, axis=0)  # create batch

    # Prediction
    predictions = model.predict(imgs_array, verbose=0)

    # Process results
    for i, prob in enumerate(predictions):
        prob_val = prob[0]
        label = "A-fib" if prob_val >= 0.5 else "Normal"
        probs.append(prob_val)
        labels_pred.append(label)
        print(f"{os.path.basename(image_paths[i])} → {label} ({prob_val:.4f})")

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / len(image_paths)
    print(f"\nTotal images: {len(image_paths)}, Total inference time: {total_time:.4f}s, Average per image: {avg_time:.4f}s")

    return probs, labels_pred

# =========================
# Load all images from the test folder
# =========================
image_files = [
    os.path.join(test_folder, f) 
    for f in os.listdir(test_folder) 
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
]

# =========================
# Run batch inference
# =========================
predict_ecg_batch(image_files)
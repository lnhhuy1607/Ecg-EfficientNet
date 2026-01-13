import tensorflow as tf
from tensorflow.python.compiler.tensorrt import trt_convert as trt
import os

input_savedmodel = "saved_model"
output_savedmodel_trt = "saved_model_trt"
weights_file = "/home/nghia/model.h5"
input_shape = (224, 224, 3)

# ===============================
# 1. Build original architecture
# ===============================
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models

base_model = EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(224, 224, 3),
    pooling='avg'
)

model = models.Sequential([
    base_model,
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.8),
    layers.Dense(1, activation='sigmoid')
])

# Load weights
model.load_weights(weights_file)
print("Loaded .h5 weights.")

# Save SavedModel (bắt buộc để convert TRT)
tf.saved_model.save(model, input_savedmodel)
print("Saved model → saved_model/")

# ======================================
# 2. Convert to TensorRT FP16 (API cũ)
# ======================================
conversion_params = trt.DEFAULT_TRT_CONVERSION_PARAMS._replace(
    precision_mode=trt.TrtPrecisionMode.FP16,
    max_workspace_size_bytes=1 << 28   # 256MB
)

converter = trt.TrtGraphConverter(
    input_saved_model_dir=input_savedmodel,
    conversion_params=conversion_params
)

# Let TF-TRT convert graph
converter.convert()

# Save optimized model
converter.save(output_savedmodel_trt)
print("Converted → saved_model_trt/ (TensorRT FP16)")

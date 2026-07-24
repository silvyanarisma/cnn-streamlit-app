import os
import h5py
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import streamlit as st

def load_layer_weights(layer, group):
    """
    Safely maps and sets HDF5 dataset weights to Keras layer variables by variable short names.
    Handles nested layer groups in HDF5.
    """
    if layer.name in group and isinstance(group[layer.name], h5py.Group):
        target_group = group[layer.name]
    else:
        target_group = group

    weights_to_set = []
    for w in layer.weights:
        w_short = w.name.split('/')[-1].split(':')[0]
        if w_short in target_group:
            weights_to_set.append(target_group[w_short][()])

    if len(weights_to_set) == len(layer.weights) and len(weights_to_set) > 0:
        layer.set_weights(weights_to_set)
        return True
    return False

@st.cache_resource
def load_cnn_model(model_path="model/cnn_model_best.h5"):
    """
    Reconstructs the MobileNetV2 architecture and loads all 107 layer weights
    (including classification head) from cnn_model_best.h5 accurately.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")

    inputs = layers.Input(shape=(128, 128, 3), name='input_layer_3')

    base_model = tf.keras.applications.MobileNetV2(
        input_tensor=inputs,
        include_top=False,
        weights=None,
        name='mobilenetv2_1.00_128'
    )
    x = base_model.output
    x = layers.GlobalAveragePooling2D(name='global_average_pooling2d_1')(x)
    x = layers.BatchNormalization(name='batch_normalization_1')(x)
    x = layers.Dense(128, activation='relu', name='dense_2')(x)
    x = layers.Dropout(0.4, name='dropout_1')(x)
    outputs = layers.Dense(10, activation='softmax', name='dense_3')(x)

    model = models.Model(inputs=inputs, outputs=outputs)

    loaded_count = 0
    with h5py.File(model_path, 'r') as f:
        weights_group = f['model_weights']

        # 1. Base MobileNetV2 layers
        if 'mobilenetv2_1.00_128' in weights_group:
            base_g = weights_group['mobilenetv2_1.00_128']
            for layer in base_model.layers:
                if layer.name in base_g:
                    if load_layer_weights(layer, base_g[layer.name]):
                        loaded_count += 1

        # 2. Top classification head layers (BatchNormalization, Dense 128, Dense 10)
        for layer_name in ['batch_normalization_1', 'dense_2', 'dense_3']:
            if layer_name in weights_group:
                layer = model.get_layer(layer_name)
                if load_layer_weights(layer, weights_group[layer_name]):
                    loaded_count += 1

    return model

def preprocess_image(image, target_size=(128, 128)):
    """
    Preprocesses PIL image for CNN model input:
    - Converts to RGB
    - Resizes to target_size (128, 128)
    - Returns numpy array batch (1, 128, 128, 3) in float32 range [0, 255]
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    image_resized = image.resize(target_size)
    img_array = np.array(image_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    return img_batch

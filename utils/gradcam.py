import tensorflow as tf
import numpy as np
import cv2
import os


def generate_gradcam(model, img_array):

    # --------------------------------------------------
    # 1️⃣ ENSURE MODEL IS BUILT
    # --------------------------------------------------
    _ = model(img_array)

    # --------------------------------------------------
    # 2️⃣ FIND LAST Conv2D LAYER
    # --------------------------------------------------
    last_conv_layer = None
    for layer in model.layers[::-1]:
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            break

    if last_conv_layer is None:
        return None

    # --------------------------------------------------
    # 3️⃣ CREATE INTERMEDIATE MODEL (NO model.output)
    # --------------------------------------------------
    conv_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=last_conv_layer.output
    )

    # --------------------------------------------------
    # 4️⃣ GRADIENT COMPUTATION
    # --------------------------------------------------
    with tf.GradientTape() as tape:
        conv_outputs = conv_model(img_array)
        tape.watch(conv_outputs)

        predictions = model(img_array)
        class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()


def save_gradcam(original_img, heatmap, filename):

    if heatmap is None:
        gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
        heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)
    else:
        heatmap = cv2.resize(
            heatmap,
            (original_img.shape[1], original_img.shape[0])
        )
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)

    os.makedirs("static/heatmaps", exist_ok=True)
    path = f"static/heatmaps/{filename}"
    cv2.imwrite(path, overlay)

    return path

import cv2
import numpy as np
import os

def apply_segmentation(original_img, mask, filename):
    """
    original_img : original brain image (OpenCV format)
    mask         : binary mask from segmentation model
    filename     : output image name
    """

    # Resize mask to image size
    mask = cv2.resize(mask, (original_img.shape[1], original_img.shape[0]))

    # Create red mask
    red_mask = np.zeros_like(original_img)
    red_mask[:, :, 2] = mask * 255  # red channel

    # Overlay mask on image
    overlay = cv2.addWeighted(original_img, 0.7, red_mask, 0.3, 0)

    # Save
    os.makedirs("static/segmentations", exist_ok=True)
    path = f"static/segmentations/{filename}"
    cv2.imwrite(path, overlay)

    return path

"""PneumoniaMNIST preprocessing shared by the QSVDD and QAS pipelines.

Both pipelines amplitude-embed the same vectors only as long as they share this resize, so
it lives here once instead of being copied into each.
"""

import numpy as np

IMAGE_SIZE = 16  # 16x16 = 256 = 2**8 amplitudes, i.e. 8 qubits

# MedMNIST labels PneumoniaMNIST 0 = normal, 1 = pneumonia. Class 0 is called "healthy"
# here because "normal" means "the class trained on" in the QSVDD sense.
NORMAL_CLASS_NAMES = {0: "healthy", 1: "pneumonia"}


def resize_and_flatten(images, image_size=IMAGE_SIZE):
    """images: (N, 28, 28) uint8/float array -> (N, image_size*image_size) float32,
    matching the paper's stated 28x28 -> 16x16 bilinear resize used to enable
    amplitude encoding into 8 qubits (2**8 = 256 = 16*16)."""
    import tensorflow as tf  # deferred: importing TF is slow and only this needs it

    x = images.astype(np.float32) / 255.0
    x = x[..., np.newaxis]
    x = tf.image.resize(x, (image_size, image_size), method="bilinear").numpy()
    return x.reshape(len(x), -1)

"""
Builds a single backbone's multi-scale feature-extraction classifier
(Section 3.3 / Novelty 2 of the technical report):

    input -> pretrained backbone -> tap early/mid/deep conv feature maps
          -> Global Average Pooling each tap (Eq. 5)
          -> concatenate into descriptor F (Eq. 6)
          -> Dense head -> softmax over the 6 classes
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV3Large, EfficientNetB0, ResNet50V2

import config

BACKBONE_CONSTRUCTORS = {
    "mobilenetv3": MobileNetV3Large,
    "efficientnetb0": EfficientNetB0,
    "resnet50v2": ResNet50V2,
}


def _select_multiscale_taps(base_model, fractions=(0.3, 0.6, 0.97)):
    """
    Picks three convolutional feature maps at roughly early / mid / deep
    relative depth. Selecting by relative position (rather than hard-coded
    layer names) makes this work uniformly across backbones with very
    different internal layer naming conventions.
    """
    conv_layers = [l for l in base_model.layers if len(l.output_shape) == 4]
    n = len(conv_layers)
    if n < 3:
        raise RuntimeError(f"Backbone {base_model.name} has too few conv layers to tap.")
    idxs = sorted({max(0, min(n - 1, int(f * (n - 1)))) for f in fractions})
    while len(idxs) < 3:  # guard against collisions from rounding on tiny models
        idxs.append(min(n - 1, idxs[-1] + 1))
    taps = [conv_layers[i] for i in idxs[:3]]
    return taps  # [early, mid, deep]


def build_multiscale_model(backbone_name, dense_width=256, dropout_rate=0.4,
                            unfrozen_layers=0, l2_reg=1e-5):
    """
    unfrozen_layers: number of layers (counted from the END of the backbone)
    to leave trainable for fine-tuning. 0 = fully frozen (feature extraction only).
    """
    if backbone_name not in BACKBONE_CONSTRUCTORS:
        raise ValueError(f"Unknown backbone {backbone_name}")

    constructor = BACKBONE_CONSTRUCTORS[backbone_name]
    base_model = constructor(
        include_top=False,
        weights="imagenet",
        input_shape=config.IMG_SIZE + (3,),
    )
    base_model.trainable = False
    if unfrozen_layers > 0:
        for layer in base_model.layers[-unfrozen_layers:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True

    taps = _select_multiscale_taps(base_model)
    pooled = [layers.GlobalAveragePooling2D(name=f"{backbone_name}_gap_{i}")(t.output)
              for i, t in enumerate(taps)]
    F = layers.Concatenate(name=f"{backbone_name}_multiscale_concat")(pooled)

    x = layers.Dense(dense_width, activation="relu",
                      kernel_regularizer=tf.keras.regularizers.l2(l2_reg))(F)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax",
                            name=f"{backbone_name}_output")(x)

    model = Model(inputs=base_model.input, outputs=outputs, name=f"{backbone_name}_multiscale")
    return model

"""
End-to-end single-image inference (Section 4, steps 1-10).
Loads the three trained backbones and the tuned ensemble weights, then runs
one image through the full pipeline: preprocessing -> 3 parallel backbones
-> ensemble -> decision fusion.
"""

import json
import os

import numpy as np
import tensorflow as tf
from PIL import Image

import config
from decision_fusion import decision_fusion, FusionResult


class WasteClassifier:
    def __init__(self):
        self.models = {}
        self.preprocess_fns = {}
        for name in config.BACKBONE_NAMES:
            path = os.path.join(config.MODEL_DIR, f"{name}_best.keras")
            self.models[name] = tf.keras.models.load_model(path)
            self.preprocess_fns[name] = self._preprocess_fn_for(name)

        if os.path.exists(config.CONFIG_JSON):
            with open(config.CONFIG_JSON) as f:
                cfg = json.load(f)
            self.weights = cfg.get(
                "ensemble_weights",
                {name: 1 / len(config.BACKBONE_NAMES) for name in config.BACKBONE_NAMES},
            )
        else:
            self.weights = {name: 1 / len(config.BACKBONE_NAMES) for name in config.BACKBONE_NAMES}

    @staticmethod
    def _preprocess_fn_for(name):
        if name == "mobilenetv3":
            from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
        elif name == "efficientnetb0":
            from tensorflow.keras.applications.efficientnet import preprocess_input
        elif name == "resnet50v2":
            from tensorflow.keras.applications.resnet_v2 import preprocess_input
        return preprocess_input

    def _load_image(self, image) -> np.ndarray:
        """Accepts a file path, PIL.Image, or numpy array; returns HxWx3 uint8."""
        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            img = image.convert("RGB")
        else:
            img = Image.fromarray(image).convert("RGB")
        img = img.resize(config.IMG_SIZE)
        return np.array(img)

    def predict(self, image) -> FusionResult:
        raw = self._load_image(image)
        per_backbone_probs = {}
        for name, model in self.models.items():
            x = raw.astype("float32")[None, ...]  # add batch dim
            x = self.preprocess_fns[name](x)
            probs = model.predict(x, verbose=0)[0]
            per_backbone_probs[name] = probs
        return decision_fusion(per_backbone_probs, self.weights)


if __name__ == "__main__":
    import sys
    clf = WasteClassifier()
    result = clf.predict(sys.argv[1])
    print(result)

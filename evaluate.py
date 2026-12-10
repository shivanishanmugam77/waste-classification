"""
Evaluates each individual backbone and the full ensemble on the held-out
test split, reporting macro Precision/Recall/F1/Accuracy (Eq. 15-18) —
this is what you paste into the paper's Experimental Results / ablation table.

Run:
    python evaluate.py
"""

import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

import config
from data_pipeline import build_dataset
from decision_fusion import ensemble_probabilities


def evaluate_all():
    per_backbone_probs = {}
    y_true = None

    for name in config.BACKBONE_NAMES:
        model = tf.keras.models.load_model(os.path.join(config.MODEL_DIR, f"{name}_best.keras"))
        test_ds = build_dataset("test", name, augment=False, shuffle=False)

        preds, labels = [], []
        for x, y in test_ds:
            preds.append(model.predict(x, verbose=0))
            labels.append(y.numpy())
        probs = np.concatenate(preds, axis=0)
        per_backbone_probs[name] = probs
        if y_true is None:
            y_true = np.concatenate(labels, axis=0)

        y_pred = np.argmax(probs, axis=1)
        y_t = np.argmax(y_true, axis=1)
        acc = float(np.mean(y_pred == y_t))
        print(f"\n--- {name} standalone test accuracy: {acc:.4f} ---")
        print(classification_report(y_t, y_pred, target_names=config.CLASS_NAMES, digits=4))

    if os.path.exists(config.CONFIG_JSON):
        with open(config.CONFIG_JSON) as f:
            weights = json.load(f).get(
                "ensemble_weights",
                {name: 1 / len(config.BACKBONE_NAMES) for name in config.BACKBONE_NAMES},
            )
    else:
        weights = {name: 1 / len(config.BACKBONE_NAMES) for name in config.BACKBONE_NAMES}

    ensemble_probs = ensemble_probabilities(per_backbone_probs, weights)
    y_pred = np.argmax(ensemble_probs, axis=1)
    y_t = np.argmax(y_true, axis=1)
    acc = float(np.mean(y_pred == y_t))

    print(f"\n{'='*70}\nEnsemble test accuracy: {acc:.4f}\n{'='*70}")
    print(classification_report(y_t, y_pred, target_names=config.CLASS_NAMES, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_t, y_pred))


if __name__ == "__main__":
    evaluate_all()

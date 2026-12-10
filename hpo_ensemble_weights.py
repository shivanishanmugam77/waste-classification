"""
Optuna hyperparameter optimisation for the ensemble weights w1, w2, w3
(Section 3.4 / Eq. 2-3 of the report): searches the probability simplex to
find the convex combination of the three trained backbones' softmax outputs
that maximises validation accuracy.

This is fast because it reuses the already-trained models' predictions on
the validation set rather than retraining anything — it is the piece of the
report's "Optuna is free to search over the weights wi" claim that actually
runs quickly.

Run:
    python hpo_ensemble_weights.py --trials 100
"""

import argparse
import json
import os

import numpy as np
import optuna
import tensorflow as tf

import config
from data_pipeline import build_dataset


def get_val_probabilities():
    """Returns per-backbone softmax predictions and true labels on the val set."""
    probs = {}
    y_true = None
    for name in config.BACKBONE_NAMES:
        model_path = os.path.join(config.MODEL_DIR, f"{name}_best.keras")
        model = tf.keras.models.load_model(model_path)
        val_ds = build_dataset("val", name, augment=False, shuffle=False)

        preds, labels = [], []
        for x, y in val_ds:
            preds.append(model.predict(x, verbose=0))
            labels.append(y.numpy())
        probs[name] = np.concatenate(preds, axis=0)
        if y_true is None:
            y_true = np.concatenate(labels, axis=0)
    return probs, y_true


def objective_factory(probs, y_true):
    def objective(trial):
        raw = [trial.suggest_float(f"raw_{n}", 0.01, 1.0) for n in config.BACKBONE_NAMES]
        weights = np.array(raw) / sum(raw)  # project onto the simplex (Eq. 3)

        ensemble = sum(w * probs[n] for w, n in zip(weights, config.BACKBONE_NAMES))
        preds = np.argmax(ensemble, axis=1)
        labels = np.argmax(y_true, axis=1)
        accuracy = float(np.mean(preds == labels))
        return accuracy
    return objective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()

    print("Computing validation-set probabilities for each backbone...")
    probs, y_true = get_val_probabilities()

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=config.SEED))
    study.optimize(objective_factory(probs, y_true), n_trials=args.trials)

    raw = [study.best_params[f"raw_{n}"] for n in config.BACKBONE_NAMES]
    best_weights = (np.array(raw) / sum(raw)).tolist()
    weight_dict = dict(zip(config.BACKBONE_NAMES, best_weights))

    print("\nBest ensemble weights (Eq. 2-3):")
    for name, w in weight_dict.items():
        print(f"  {name:15s}: {w:.4f}")
    print(f"Best validation ensemble accuracy: {study.best_value:.4f}")

    cfg = {}
    if os.path.exists(config.CONFIG_JSON):
        with open(config.CONFIG_JSON) as f:
            cfg = json.load(f)
    cfg["ensemble_weights"] = weight_dict
    cfg["val_ensemble_accuracy"] = study.best_value
    with open(config.CONFIG_JSON, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Saved to {config.CONFIG_JSON}")


if __name__ == "__main__":
    main()

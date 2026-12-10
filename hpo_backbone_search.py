"""
OPTIONAL / computationally heavy: joint Optuna search over learning rate,
dropout rate, dense-layer width, and number of unfrozen layers for ONE
backbone at a time (Section 3.4 of the report). Each trial trains a fresh
model for a few epochs, so this is expensive — only run it if you have GPU
time to spare. The main pipeline works fine with train.py's defaults.

Run:
    python hpo_backbone_search.py --backbone efficientnetb0 --trials 20 --epochs 5
"""

import argparse
import json
import os

import optuna
import tensorflow as tf

import config
from data_pipeline import build_dataset
from multiscale_model import build_multiscale_model


def objective_factory(backbone_name, epochs):
    def objective(trial):
        dense_width = trial.suggest_categorical("dense_width", [128, 192, 256, 384, 512])
        dropout_rate = trial.suggest_float("dropout_rate", 0.2, 0.6)
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        unfrozen_layers = trial.suggest_int("unfrozen_layers", 0, 40, step=10)

        train_ds = build_dataset("train", backbone_name)
        val_ds = build_dataset("val", backbone_name)

        model = build_multiscale_model(backbone_name, dense_width=dense_width,
                                        dropout_rate=dropout_rate,
                                        unfrozen_layers=unfrozen_layers)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=0)
        return max(history.history["val_accuracy"])
    return objective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=config.BACKBONE_NAMES, required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=config.SEED))
    study.optimize(objective_factory(args.backbone, args.epochs), n_trials=args.trials)

    print("Best hyperparameters:", study.best_params)
    print("Best val accuracy:", study.best_value)

    cfg = {}
    if os.path.exists(config.CONFIG_JSON):
        with open(config.CONFIG_JSON) as f:
            cfg = json.load(f)
    cfg.setdefault("backbone_hparams", {})[args.backbone] = study.best_params
    with open(config.CONFIG_JSON, "w") as f:
        json.dump(cfg, f, indent=2)


if __name__ == "__main__":
    main()

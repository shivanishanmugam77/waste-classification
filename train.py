"""
Trains each of the three multi-scale backbone models independently
(Section 2 / Section 4 steps 2-4 of the inference flow), using two-phase
transfer learning:
    Phase 1: backbone frozen, train the multi-scale head only.
    Phase 2: unfreeze the top N layers and fine-tune end-to-end at a low LR.

Run:
    python train.py --backbone mobilenetv3
    python train.py --backbone efficientnetb0
    python train.py --backbone resnet50v2
    python train.py --backbone all           # trains all three sequentially
"""

import argparse
import os

import tensorflow as tf

import config
from data_pipeline import build_dataset
from multiscale_model import build_multiscale_model


def train_one_backbone(backbone_name, dense_width=256, dropout_rate=0.4,
                        unfrozen_layers=30, head_epochs=8, finetune_epochs=12,
                        head_lr=1e-3, finetune_lr=1e-5):
    print(f"\n{'='*70}\nTraining backbone: {backbone_name}\n{'='*70}")

    train_ds = build_dataset("train", backbone_name)
    val_ds = build_dataset("val", backbone_name)

    model = build_multiscale_model(backbone_name, dense_width=dense_width,
                                    dropout_rate=dropout_rate, unfrozen_layers=0)

    model.compile(optimizer=tf.keras.optimizers.Adam(head_lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    ckpt_path = os.path.join(config.MODEL_DIR, f"{backbone_name}_best.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_accuracy",
                                            save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4,
                                          restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    print("-- Phase 1: training multi-scale head (backbone frozen) --")
    model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, callbacks=callbacks)

    print("-- Phase 2: fine-tuning top layers --")
    for layer in model.layers[-unfrozen_layers:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(finetune_lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=finetune_epochs, callbacks=callbacks)

    model.save(ckpt_path)
    print(f"Saved best model to {ckpt_path}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=config.BACKBONE_NAMES + ["all"], default="all")
    parser.add_argument("--head_epochs", type=int, default=8)
    parser.add_argument("--finetune_epochs", type=int, default=12)
    args = parser.parse_args()

    targets = config.BACKBONE_NAMES if args.backbone == "all" else [args.backbone]
    for name in targets:
        train_one_backbone(name, head_epochs=args.head_epochs,
                            finetune_epochs=args.finetune_epochs)


if __name__ == "__main__":
    main()

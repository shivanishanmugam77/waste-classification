"""
Data pipeline: downloads the authorized public "Garbage Classification"
dataset (mostafaabla/garbage-classification, Kaggle) and reorganizes it into
the six target categories declared in the technical report, then exposes
tf.data.Dataset builders for train/val/test with per-backbone preprocessing.

No image is hand-labelled: every raw label comes from the original,
independently-collected and licensed Kaggle dataset. We only *group*
existing labels (e.g. brown-glass + green-glass + white-glass -> glass).
"""

import os
import random
import shutil

import tensorflow as tf

import config


def download_raw_dataset():
    """Downloads the Kaggle dataset via kagglehub (public dataset, no manual curation)."""
    import kagglehub
    print(f"Downloading '{config.KAGGLE_DATASET}' via kagglehub ...")
    path = kagglehub.dataset_download(config.KAGGLE_DATASET)
    print(f"Dataset cached at: {path}")
    return path


def _find_class_folders(raw_root):
    """The kaggle archive nests folders; locate the 12 raw class sub-folders."""
    found = {}
    for dirpath, dirnames, _ in os.walk(raw_root):
        for d in dirnames:
            if d in config.RAW_TO_TARGET and d not in found:
                found[d] = os.path.join(dirpath, d)
    return found


def organize_dataset(raw_root, force=False):
    """
    Builds:
        data_split/train/<class>/*.jpg
        data_split/val/<class>/*.jpg
        data_split/test/<class>/*.jpg
    by remapping the 12 raw sub-folders into the 6 target classes and doing a
    deterministic, stratified 70/15/15 split per raw sub-folder.
    """
    if os.path.isdir(config.SPLIT_DATA_DIR) and not force:
        print(f"'{config.SPLIT_DATA_DIR}' already exists — skipping reorganize "
              f"(pass force=True to rebuild).")
        return

    random.seed(config.SEED)
    class_folders = _find_class_folders(raw_root)
    missing = set(config.RAW_TO_TARGET) - set(class_folders)
    if missing:
        raise RuntimeError(f"Could not locate raw class folders: {missing}. "
                            f"Check the extracted dataset structure under {raw_root}.")

    for split in ("train", "val", "test"):
        for cls in config.CLASS_NAMES:
            os.makedirs(os.path.join(config.SPLIT_DATA_DIR, split, cls), exist_ok=True)

    for raw_name, target_name in config.RAW_TO_TARGET.items():
        src_dir = class_folders[raw_name]
        files = [f for f in os.listdir(src_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(files)

        n = len(files)
        n_train = int(n * config.TRAIN_SPLIT)
        n_val = int(n * config.VAL_SPLIT)
        splits = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }
        for split, split_files in splits.items():
            dst_dir = os.path.join(config.SPLIT_DATA_DIR, split, target_name)
            for fname in split_files:
                # prefix with raw_name to avoid filename collisions across merged sub-classes
                dst_name = f"{raw_name}_{fname}"
                shutil.copyfile(os.path.join(src_dir, fname), os.path.join(dst_dir, dst_name))

        print(f"{raw_name:12s} -> {target_name:14s} | {n:5d} images "
              f"(train {len(splits['train'])}, val {len(splits['val'])}, test {len(splits['test'])})")

    print("Dataset organized at:", config.SPLIT_DATA_DIR)


# ---------------------------------------------------------------------------
# tf.data builders
# ---------------------------------------------------------------------------
def _augmentation_layers():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
        tf.keras.layers.RandomBrightness(0.15),
    ], name="augmentation")


def _get_preprocess_fn(backbone_name):
    if backbone_name == "mobilenetv3":
        from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
    elif backbone_name == "efficientnetb0":
        from tensorflow.keras.applications.efficientnet import preprocess_input
    elif backbone_name == "resnet50v2":
        from tensorflow.keras.applications.resnet_v2 import preprocess_input
    else:
        raise ValueError(backbone_name)
    return preprocess_input


def build_dataset(split, backbone_name, augment=None, shuffle=None):
    """
    split: "train" | "val" | "test"
    Returns a batched, prefetched tf.data.Dataset yielding (image, one_hot_label)
    preprocessed for the given backbone (Eq. 1 — ImageNet-matched normalisation,
    applied via each backbone's own official preprocess_input).
    """
    directory = os.path.join(config.SPLIT_DATA_DIR, split)
    if augment is None:
        augment = (split == "train")
    if shuffle is None:
        shuffle = (split == "train")

    ds = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        class_names=config.CLASS_NAMES,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        seed=config.SEED,
    )

    preprocess_fn = _get_preprocess_fn(backbone_name)
    aug = _augmentation_layers() if augment else None

    def _map(x, y):
        if aug is not None:
            x = aug(x, training=True)
        x = preprocess_fn(x)
        return x, y

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


if __name__ == "__main__":
    raw_path = download_raw_dataset()
    organize_dataset(raw_path)

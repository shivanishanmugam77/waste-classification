"""
Central configuration for the AI-Powered Smart Waste Classification system.
Every other script imports from this file — edit paths / thresholds here only.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "raw_dataset")          # downloaded Kaggle dataset
SPLIT_DATA_DIR = os.path.join(PROJECT_ROOT, "data_split")         # remapped train/val/test folders
MODEL_DIR = os.path.join(PROJECT_ROOT, "saved_models")
CONFIG_JSON = os.path.join(PROJECT_ROOT, "ensemble_config.json")  # stores learned weights + hparams

os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Data — authorized public dataset (NOT hand-built)
# ---------------------------------------------------------------------------
# "Garbage Classification" by mostafaabla on Kaggle: 15,515 images, 12 labelled
# classes, CC-licensed, independently collected. https://www.kaggle.com/datasets/
# mostafaabla/garbage-classification
KAGGLE_DATASET = "mostafaabla/garbage-classification"

# Six target categories used throughout the project (per the technical report)
CLASS_NAMES = ["plastic", "glass", "paper", "organic_waste", "e_waste", "general_waste"]
NUM_CLASSES = len(CLASS_NAMES)

# Mapping from the 12 raw Kaggle sub-folders -> the 6 target categories.
# This ONLY groups existing, dataset-provided labels — no image is manually
# relabelled. "metal" is intentionally excluded: it doesn't map cleanly onto
# any of the six categories declared in the report, so it is dropped rather
# than force-mapped (documented as a scope decision in the README).
RAW_TO_TARGET = {
    "plastic":     "plastic",
    "brown-glass": "glass",
    "green-glass": "glass",
    "white-glass": "glass",
    "paper":       "paper",
    "cardboard":   "paper",
    "biological":  "organic_waste",
    "battery":     "e_waste",
    "trash":       "general_waste",
    "clothes":     "general_waste",
    "shoes":       "general_waste",
    # "metal": excluded on purpose
}

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# ---------------------------------------------------------------------------
# Backbones
# ---------------------------------------------------------------------------
BACKBONE_NAMES = ["mobilenetv3", "efficientnetb0", "resnet50v2"]

# ---------------------------------------------------------------------------
# Decision-fusion thresholds (Section 3.5 / 3.6 of the report)
# ---------------------------------------------------------------------------
OOD_THRESHOLD = 0.50
CONFIDENCE_THRESHOLD = 0.60

# Reliability-score weights (Eq. 13): alpha*Agreement + beta*Gap + gamma*Confidence
RELIABILITY_WEIGHTS = {"alpha": 1 / 3, "beta": 1 / 3, "gamma": 1 / 3}
RELIABILITY_BANDS = {"high": 0.75, "medium": 0.50}  # >=high -> High, >=medium -> Medium, else Low

# ---------------------------------------------------------------------------
# Disposal recommendations shown in the Streamlit app
# ---------------------------------------------------------------------------
DISPOSAL_RECOMMENDATIONS = {
    "plastic": "Rinse and place in the recyclable-plastics bin.",
    "glass": "Rinse and place in the glass recycling bin (remove caps).",
    "paper": "Keep dry and place in the paper/cardboard recycling bin.",
    "organic_waste": "Place in the compost/organic-waste bin.",
    "e_waste": "Do not put in household bins — drop off at an authorized e-waste collection point.",
    "general_waste": "Place in the general (non-recyclable) waste bin.",
}

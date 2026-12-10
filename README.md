# AI-Powered Smart Waste Classification

Implementation of the architecture in *AI-Powered Smart Waste Classification Using
Ensemble Deep Learning, Multi-Scale Feature Extraction, Confidence Filtering, and
Decision Fusion* — three CNN backbones, multi-scale feature fusion, Optuna-tuned
ensemble weights, OOD/confidence gating, decision fusion, and a Streamlit app.

## Dataset (authorized, not hand-built)

Uses **"Garbage Classification" by mostafaabla on Kaggle**
(`mostafaabla/garbage-classification`, 15,515 images, 12 labelled classes, CC
license): https://www.kaggle.com/datasets/mostafaabla/garbage-classification

`data_pipeline.py` only **groups** the dataset's own existing labels into the
six categories used in the report — no image is manually relabelled:

| Raw Kaggle class | → Target category |
|---|---|
| plastic | plastic |
| brown-glass, green-glass, white-glass | glass |
| paper, cardboard | paper |
| biological | organic_waste |
| battery | e_waste |
| trash, clothes, shoes | general_waste |
| metal | *excluded* (doesn't map cleanly to any of the six categories) |

## 1. Save the project

Download all files into one folder, e.g. `waste_classification/`, keeping this
exact file layout:

```
waste_classification/
├── config.py
├── data_pipeline.py
├── multiscale_model.py
├── train.py
├── hpo_ensemble_weights.py
├── hpo_backbone_search.py     (optional)
├── decision_fusion.py
├── inference.py
├── evaluate.py
├── app.py
├── requirements.txt
└── README.md   (this file)
```

## 2. Set up the environment

A GPU (even a free Colab/Kaggle GPU) is strongly recommended — training three
CNN backbones on CPU will be very slow.

```bash
cd waste_classification
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Kaggle authentication for `kagglehub` (only needed once): create a Kaggle
account, go to Account → Create New API Token, download `kaggle.json`, then
either place it at `~/.kaggle/kaggle.json` or set:
```bash
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_key
```

## 3. Download and organize the dataset

```bash
python data_pipeline.py
```
This downloads the Kaggle dataset via `kagglehub` and builds
`data_split/{train,val,test}/<class>/...` (70/15/15 split).

## 4. Train the three backbones

```bash
python train.py --backbone all
```
(or train one at a time with `--backbone mobilenetv3` / `efficientnetb0` /
`resnet50v2`). Each run saves its best checkpoint to
`saved_models/<backbone>_best.keras`.

## 5. Tune the ensemble weights with Optuna

```bash
python hpo_ensemble_weights.py --trials 100
```
Searches the weight simplex (Eq. 2–3) on validation predictions and writes
the best weights to `ensemble_config.json`. This is fast (no retraining).

*(Optional, heavy)* full joint HPO of learning rate / dropout / dense width /
unfrozen layers for a single backbone:
```bash
python hpo_backbone_search.py --backbone efficientnetb0 --trials 20 --epochs 5
```

## 6. Evaluate on the held-out test set

```bash
python evaluate.py
```
Prints per-backbone and ensemble macro Precision/Recall/F1/Accuracy
(Eq. 15–18) and a confusion matrix — this is what feeds the paper's
results/ablation tables.

## 7. Run the Streamlit app

```bash
streamlit run app.py
```
Opens a browser UI: upload an image, get the predicted category, disposal
tip, per-backbone breakdown, confidence bar, and reliability grade
(High/Medium/Low), with "Unknown waste" / "Uncertain" outcomes when the OOD
(0.50) or confidence (0.60) gates trip.

## Notes / limitations (carried over from the technical report)

- The OOD (0.50) and confidence (0.60) thresholds are fixed floors, not
  calibrated against a validation ROC/PR curve — tune them in `config.py`
  if you run a threshold-sensitivity study.
- OOD detection here is maximum-softmax-probability (MSP) based, the
  simplest open-set baseline; it can be confidently wrong on genuinely novel
  inputs. Temperature scaling or Mahalanobis-distance detection are natural
  upgrades.
- `metal` is excluded from the label set by design (see dataset mapping
  table above), since the report defines exactly six categories.

# Explainable Chest X-Ray Screening

A portfolio project applying explainable AI to medical imaging: a MONAI-based
DenseNet121 classifier that screens chest X-rays for pneumonia, paired with
Grad-CAM explanations so every prediction shows *what* the model attended to,
not just a label.

## Why this project

Clinical AI adoption doesn't stall on model accuracy — it stalls on trust.
A classifier that says "pneumonia, 92% confidence" is far less useful to a
clinician, an administrator, or a regulator than one that also shows *why*:
which region of the image drove the call, and how confident the model
actually is. That's the gap this project targets, using explainability
techniques from my PhD research (XAI & NLP) applied to a new modality
(imaging) and a new domain (clinical screening).

This mirrors language already used across NZ health-tech: patient portals
talk about trust in health records; clinical analytics platforms talk about
"evidence and quality measures." Explainability is the common thread that
makes AI outputs usable by both patients and clinicians — this project is a
concrete demonstration of that, generalizable beyond any single company.

## What's here

- **`src/data.py`** — MONAI `Dataset`/transform pipeline for the chest X-ray
  pneumonia dataset, with a proper stratified train/val split (the dataset's
  own "val" folder has only 16 images — too small to trust).
- **`src/model.py`** — DenseNet121 (ImageNet-pretrained, fine-tuned) — chosen
  because it's MONAI's own reference architecture for chest X-ray tasks, not
  an arbitrary pick.
- **`src/evaluate.py`** — accuracy, sensitivity, specificity, ROC-AUC,
  confusion matrix. Sensitivity/specificity matter more than raw accuracy
  here: missing a pneumonia case is far costlier than a false alarm.
- **`src/explain.py`** — Grad-CAM via `monai.visualize.GradCAM`, kept inside
  the MONAI ecosystem end-to-end rather than pulling in a separate library.
- **`notebooks/01_train_evaluate.ipynb`** — end-to-end training and
  evaluation.
- **`notebooks/02_explainability.ipynb`** — Grad-CAM on both correct and
  incorrect predictions, with a short discussion of what the heatmaps show
  (and don't).
- **`app/streamlit_app.py`** — live demo: upload an X-ray, get a prediction,
  confidence score, and Grad-CAM overlay.

## Setup

```bash
conda create -n healthai python=3.11
conda activate healthai
pip install -r requirements.txt
```

Dataset (Kaggle "Chest X-Ray Images (Pneumonia)", requires a free Kaggle
account and API token at `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip
```

Then run `notebooks/01_train_evaluate.ipynb` to train and save a checkpoint
to `models/densenet121_chest_xray.pt`, followed by
`notebooks/02_explainability.ipynb` for the Grad-CAM analysis, and
`streamlit run app/streamlit_app.py` for the live demo.

Trains in minutes on Apple Silicon (MPS) — no discrete GPU required.

## Disclaimer

Research/portfolio project, not a validated diagnostic device.

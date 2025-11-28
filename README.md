# KSA Image Classification Prototype

This project is a prototype for land-cover or crop-type classification based on KSA (Area Sampling Frame) imagery.  
Because real imagery cannot be shared, this repo uses a proxy dataset to demonstrate:

- Image preprocessing
- Baseline classification model (MLP proxy for CNN)
- Metrics + confusion matrix
- Reproducible notebook for experimentation

This structure mirrors the workflow for future BPS development using satellite/drone images.

---

## 📌 What This Prototype Demonstrates

Although a proxy dataset is used (digits dataset), the pipeline shows:

- How images are loaded
- How a classifier is trained
- How accuracy and confusion matrix are generated
- How outputs are logged into the `results/` folder

Once replaced with real KSA imagery, the workflow remains the same.

---

## 🔧 Files

- `model.py` — main training + evaluation script
- `notebook.ipynb` — interactive version
- `results/` — folder where evaluation results are saved

Outputs include:

- `mlp_metrics.txt`
- `confusion_matrix.png`

---

## 🚀 Future Enhancements

- Replace proxy dataset with actual KSA geospatial imagery
- Add CNN (PyTorch) model
- Integrate multi-temporal (time‑series) layers
- Add segmentation (UNet) architecture
- Add spatial reference calculation

---

## 🎯 Relevance for BPS & KAUST Application

This project demonstrates your ability to:

- Build ML pipelines
- Handle image data
- Create reproducible experiments
- Work on geospatial survey/MoF agriculture tasks
- Connect statistical workflows with ML models

Highly relevant for research in:

- Remote sensing
- Computer vision
- Agricultural statistics modernization

# KSA Image Classification (PyTorch CNN Prototype)

This repo now contains a PyTorch-based CNN prototype to demonstrate an image classification pipeline
that can be adapted to KSA (Area Sampling Frame) imagery.

Files:

- `cnn_train.py` : main training script (PyTorch)
- `notebook_cells.txt` : ready-to-run Jupyter notebook cells (copy into a new notebook)
- `results/` : saved models and plots after running the script
- `requirements.txt` : Python libs

Usage:

1. Install requirements (see below)
2. Run `python cnn_train.py` to train a small CNN on synthetic image data
3. Replace the dataset loader in `cnn_train.py` with your actual KSA dataset loader when available

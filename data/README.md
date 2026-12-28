# Dataset Directory

This project uses the **Breast Cancer Wisconsin (Diagnostic)** dataset.

- **Official UCI Source**: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Built-in Scikit-learn Loader**: `sklearn.datasets.load_breast_cancer`
- **Samples**: 569 tumor biopsies (357 Benign, 212 Malignant)
- **Features**: 30 numeric features computed from digitized images of fine needle aspirate (FNA) of breast masses (10 mean, 10 standard error, 10 worst/largest values).

## Class Encoding Convention

For clinical clarity, this project explicitly remaps the target labels from Scikit-learn's default encoding so that the cancerous class is the positive class (`1`):

| Encoded Label | Diagnosis | Count | Description |
| :--- | :--- | :--- | :--- |
| `0` | Benign (B) | 357 | Non-cancerous |
| `1` | Malignant (M) | 212 | Cancerous |

When `python -m src.train_model` runs, a clean CSV snapshot is saved to `data/breast_cancer_wisconsin.csv` for transparency and exploration. If you place the original UCI `wdbc.data` file in this directory, `src/data_loader.py` can also load directly from it.

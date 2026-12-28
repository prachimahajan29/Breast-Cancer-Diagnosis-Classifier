"""Central configuration for the Breast Cancer Diagnosis Classifier project."""

from pathlib import Path

# Project directories (Windows-safe using pathlib)
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
IMAGES_DIR: Path = ASSETS_DIR / "images"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Key file paths
DATASET_CSV_PATH: Path = DATA_DIR / "breast_cancer_wisconsin.csv"
UCI_DATA_PATH: Path = DATA_DIR / "wdbc.data"
MODEL_PATH: Path = MODELS_DIR / "breast_cancer_svm.pkl"
SHAP_ARTIFACTS_PATH: Path = MODELS_DIR / "shap_artifacts.pkl"
METRICS_PATH: Path = REPORTS_DIR / "model_metrics.json"
CLASSIFICATION_REPORT_PATH: Path = REPORTS_DIR / "classification_report.txt"
FEATURE_STATS_PATH: Path = MODELS_DIR / "feature_stats.json"
HISTORY_PATH: Path = DATA_DIR / "prediction_history.json"
USERS_PATH: Path = DATA_DIR / "users.json"
HERO_IMAGE_PATH: Path = IMAGES_DIR / "hero_medical_ai.jpg"

# Sample / Demo account metadata (password is ALWAYS stored salted & hashed, never plaintext)
DEMO_USER_NAME: str = "Demo User"
DEMO_USER_EMAIL: str = "demo@example.com"

# Reproducibility and split configuration
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

# Class encoding (medically intuitive: Malignant is the positive class = 1)
LABEL_MAP: dict[int, str] = {
    0: "Benign",
    1: "Malignant",
}
LABEL_SHORT_MAP: dict[int, str] = {
    0: "B",
    1: "M",
}
POSITIVE_CLASS: int = 1
NEGATIVE_CLASS: int = 0

# Canonical 30 feature names in exact scikit-learn Wisconsin dataset order
FEATURE_NAMES: list[str] = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]

FEATURE_GROUPS: dict[str, list[str]] = {
    "Mean Features (10)": FEATURE_NAMES[0:10],
    "Standard Error Features (10)": FEATURE_NAMES[10:20],
    "Worst (Largest) Features (10)": FEATURE_NAMES[20:30],
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "mean radius": "Mean distance from center to points on the perimeter (cell nucleus size).",
    "mean texture": "Mean standard deviation of gray-scale values in the image.",
    "mean perimeter": "Mean size of the core tumor nucleus perimeter.",
    "mean area": "Mean area of the cell nucleus.",
    "mean smoothness": "Mean local variation in radius lengths.",
    "mean compactness": "Mean of (perimeter^2 / area - 1.0).",
    "mean concavity": "Mean severity of concave portions of the contour.",
    "mean concave points": "Mean number of concave portions of the contour.",
    "mean symmetry": "Mean symmetry of the cell nucleus.",
    "mean fractal dimension": "Mean 'coastline approximation' - 1 (boundary complexity).",
    "radius error": "Standard error of the nucleus radius.",
    "texture error": "Standard error of gray-scale texture values.",
    "perimeter error": "Standard error of the nucleus perimeter.",
    "area error": "Standard error of the nucleus area.",
    "smoothness error": "Standard error of local radius smoothness.",
    "compactness error": "Standard error of nucleus compactness.",
    "concavity error": "Standard error of contour concavity.",
    "concave points error": "Standard error of concave contour points.",
    "symmetry error": "Standard error of nucleus symmetry.",
    "fractal dimension error": "Standard error of fractal dimension.",
    "worst radius": "Worst (mean of 3 largest) nucleus radius values.",
    "worst texture": "Worst (mean of 3 largest) gray-scale texture values.",
    "worst perimeter": "Worst (mean of 3 largest) nucleus perimeter values.",
    "worst area": "Worst (mean of 3 largest) nucleus area values.",
    "worst smoothness": "Worst (mean of 3 largest) smoothness values.",
    "worst compactness": "Worst (mean of 3 largest) compactness values.",
    "worst concavity": "Worst (mean of 3 largest) concavity values.",
    "worst concave points": "Worst (mean of 3 largest) concave points values.",
    "worst symmetry": "Worst (mean of 3 largest) symmetry values.",
    "worst fractal dimension": "Worst (mean of 3 largest) fractal dimension values.",
}

# Plain-English labels for non-technical users (mapped 1:1 to canonical features)
FRIENDLY_FEATURE_LABELS: dict[str, str] = {
    "mean radius": "Average Cell Size (Radius)",
    "mean texture": "Average Surface Texture",
    "mean perimeter": "Average Cell Outline Length",
    "mean area": "Average Cell Area",
    "mean smoothness": "Average Edge Smoothness",
    "mean compactness": "Average Cell Density",
    "mean concavity": "Average Border Curve Depth",
    "mean concave points": "Average Border Indentations",
    "mean symmetry": "Average Cell Symmetry",
    "mean fractal dimension": "Average Border Detail",
    "radius error": "Variation in Cell Size",
    "texture error": "Variation in Surface Texture",
    "perimeter error": "Variation in Outline Length",
    "area error": "Variation in Cell Area",
    "smoothness error": "Variation in Edge Smoothness",
    "compactness error": "Variation in Cell Density",
    "concavity error": "Variation in Border Curve Depth",
    "concave points error": "Variation in Border Indentations",
    "symmetry error": "Variation in Cell Symmetry",
    "fractal dimension error": "Variation in Border Detail",
    "worst radius": "Largest Cell Size (Radius)",
    "worst texture": "Roughest Surface Texture",
    "worst perimeter": "Largest Cell Outline Length",
    "worst area": "Largest Cell Area",
    "worst smoothness": "Most Uneven Edge Smoothness",
    "worst compactness": "Highest Cell Density",
    "worst concavity": "Deepest Border Curve",
    "worst concave points": "Most Border Indentations",
    "worst symmetry": "Most Irregular Symmetry",
    "worst fractal dimension": "Most Complex Border Detail",
}

# Simple, everyday explanations shown in tooltips and How to Use
FRIENDLY_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "mean radius": "How wide the cells are on average, measured from the center to the edge.",
    "mean texture": "How uneven or grainy the cell surface looks on average in the lab image.",
    "mean perimeter": "The average distance all the way around each cell.",
    "mean area": "The average surface space covered by each cell.",
    "mean smoothness": "How even or bumpy the outer edges of the cells are on average.",
    "mean compactness": "How tightly packed each cell's outline is relative to its size.",
    "mean concavity": "How deeply the edges of the cells dip inward on average.",
    "mean concave points": "How many inward dips appear along the cell edges on average.",
    "mean symmetry": "How evenly balanced both sides of each cell look on average.",
    "mean fractal dimension": "How fine or jagged the cell border looks on average.",
    "radius error": "How much cell sizes differ from one cell to another in the sample.",
    "texture error": "How much the surface graininess varies across the sample.",
    "perimeter error": "How much the outline lengths vary across the sample.",
    "area error": "How much the cell areas differ from each other in the sample.",
    "smoothness error": "How much edge smoothness changes across the sample.",
    "compactness error": "How much cell compactness varies across the sample.",
    "concavity error": "How much inward border depth varies across the sample.",
    "concave points error": "How much the number of border dips varies across the sample.",
    "symmetry error": "How much cell symmetry varies across the sample.",
    "fractal dimension error": "How much border complexity varies across the sample.",
    "worst radius": "The average size of the three largest cells found in the sample.",
    "worst texture": "The average texture of the three roughest cells found in the sample.",
    "worst perimeter": "The average outline length of the three largest cells found.",
    "worst area": "The average area of the three largest cells found in the sample.",
    "worst smoothness": "The average smoothness of the three most uneven cells found.",
    "worst compactness": "The average compactness of the three densest cells found.",
    "worst concavity": "The depth of inward curves in the three most curved cells.",
    "worst concave points": "The number of inward dips in the three most indented cells.",
    "worst symmetry": "The symmetry score of the three least balanced cells found.",
    "worst fractal dimension": "The border complexity of the three most complex cells found.",
}

# Understandable group titles for the form and How to Use page
FRIENDLY_FEATURE_GROUPS: list[tuple[str, str, list[str]]] = [
    (
        "Group 1: Average Cell Measurements (10 inputs)",
        "These describe the typical size, shape, and surface of the cells in the lab sample.",
        FEATURE_NAMES[0:10],
    ),
    (
        "Group 2: Variation Between Cells (10 inputs)",
        "These show how much the measurements change from one cell to another (labeled 'error' or 'SE' on reports).",
        FEATURE_NAMES[10:20],
    ),
    (
        "Group 3: Largest or Most Irregular Cells (10 inputs)",
        "These reflect the three largest or most irregular cells seen in the lab sample (labeled 'worst' on reports).",
        FEATURE_NAMES[20:30],
    ),
]

# Hyperparameter grid for SVM GridSearchCV
SVM_PARAM_GRID: list[dict[str, list]] = [
    {
        "classifier__kernel": ["rbf"],
        "classifier__C": [0.1, 1, 5, 10, 50, 100],
        "classifier__gamma": ["scale", "auto", 0.001, 0.01, 0.05, 0.1],
    },
    {
        "classifier__kernel": ["linear"],
        "classifier__C": [0.01, 0.1, 1, 10],
    },
    {
        "classifier__kernel": ["poly"],
        "classifier__C": [0.1, 1, 10],
        "classifier__degree": [2, 3],
        "classifier__gamma": ["scale", 0.01],
    },
]

# SHAP computation settings (balanced for accuracy and runtime)
SHAP_BACKGROUND_SIZE: int = 40
SHAP_SUMMARY_SAMPLE_SIZE: int = 50
SHAP_NSAMPLES_SUMMARY: int = 160
SHAP_NSAMPLES_SINGLE: int = 200

# UI Color Palette (Premium Healthcare Analytics — Deep Navy & Teal)
COLORS: dict[str, str] = {
    "navy": "#0B1F3A",          # Deep navy blue
    "navy_mid": "#132E52",      # Mid navy accent
    "primary": "#0D9488",       # Clinical teal
    "primary_dark": "#0F766E",  # Deep teal hover
    "primary_light": "#14B8A6", # Bright teal accent
    "sky": "#0284C7",           # Analytics sky blue
    "soft_blue": "#EFF6FF",     # Soft light blue tint
    "slate": "#475569",         # Secondary text
    "muted": "#94A3B8",         # Muted labels
    "bg_soft": "#F4F8FB",       # Subtle cool-grey app background
    "card_border": "#DCE6F1",   # Crisp light blue-grey border
    "benign": "#059669",        # Emerald green (Benign / non-cancerous)
    "benign_bg": "#ECFDF5",     # Soft green tint
    "malignant": "#DC2626",     # Careful crimson (Malignant / cancerous)
    "malignant_bg": "#FEF2F2",  # Soft red tint
    "warning": "#D97706",       # Amber warning
    "warning_bg": "#FFFBEB",    # Soft amber tint
}

ML_GLOSSARY: list[dict[str, str]] = [
    {
        "term": "Support Vector Machine (SVM)",
        "category": "Algorithm",
        "definition": "A supervised ML algorithm that finds the optimal decision boundary (hyperplane) maximizing the margin between Benign and Malignant classes.",
    },
    {
        "term": "RBF Kernel (Radial Basis Function)",
        "category": "Algorithm",
        "definition": "Maps input features non-linearly into a higher-dimensional space so SVM can separate complex curved patterns between tumor classes.",
    },
    {
        "term": "StandardScaler",
        "category": "Preprocessing",
        "definition": "Transforms each feature to have mean 0 and standard deviation 1. Essential for SVM because distance calculations are sensitive to feature scales.",
    },
    {
        "term": "Data Leakage",
        "category": "Best Practice",
        "definition": "When information from the test set accidentally influences training (e.g., fitting a scaler on all data). Prevented here using a Scikit-learn Pipeline.",
    },
    {
        "term": "Stratified K-Fold CV",
        "category": "Validation",
        "definition": "Cross-validation that splits data into K folds while preserving the exact Benign/Malignant ratio in every fold for reliable evaluation.",
    },
    {
        "term": "GridSearchCV",
        "category": "Tuning",
        "definition": "Systematically tests combinations of hyperparameters (kernel, C, gamma, degree) via cross-validation to select the strongest configuration.",
    },
    {
        "term": "SHAP (SHapley Additive exPlanations)",
        "category": "Explainable AI",
        "definition": "A game-theory framework that measures how much each individual feature pushed a specific prediction up (toward Malignant) or down (toward Benign).",
    },
    {
        "term": "Platt Scaling (probability=True)",
        "category": "Calibration",
        "definition": "Fits logistic calibration over SVM decision margins to output class probability estimates between 0 and 1. Represents model confidence, not medical certainty.",
    },
    {
        "term": "IQR (Interquartile Range)",
        "category": "Statistics",
        "definition": "The spread between the 75th percentile (Q3) and 25th percentile (Q1). Values below Q1 − 1.5×IQR or above Q3 + 1.5×IQR are flagged as statistical outliers.",
    },
]

METRIC_EXPLANATIONS: dict[str, str] = {
    "Accuracy": "Fraction of all unseen test biopsies classified correctly (both Benign and Malignant). Helpful overall, though sensitive to class imbalance.",
    "Precision": "Of all cases the model predicted as Malignant, the fraction that were truly Malignant. High precision means very few false alarms (FP).",
    "Recall (Sensitivity)": "Of all truly Malignant tumors, the fraction the model successfully detected. Arguably the most critical metric in cancer screening because missed cancers (FN) are costly.",
    "Specificity": "Of all truly Benign tumors, the fraction correctly labeled Benign. High specificity reduces unnecessary follow-up anxiety and procedures.",
    "F1-Score": "Harmonic mean of Precision and Recall for the Malignant class. Balances catching cancers against avoiding false alarms.",
    "ROC-AUC": "Area Under the Receiver Operating Characteristic curve across all thresholds. 1.0 indicates perfect separation; 0.5 equals random guessing.",
    "Average Precision": "Summary area under the Precision–Recall curve, especially informative when evaluating positive-class detection performance.",
}

DISCLAIMER_TEXT: str = (
    "This application is developed for educational and research purposes only. "
    "It is not a certified medical diagnostic system. Predictions must not replace "
    "medical advice, professional evaluation, or laboratory diagnosis."
)


def ensure_directories() -> None:
    """Create all required project output directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR, ASSETS_DIR, IMAGES_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

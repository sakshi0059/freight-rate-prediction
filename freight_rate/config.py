from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

TRAIN_PATH = DATA / "train_test.csv"
VALIDATION_PATH = DATA / "validation.csv"
TEMPLATE_PATH = DATA / "validation_predictions_template.csv"
DECEMBER_PATH = DATA / "december_chart_inputs.csv"

TARGET = "posted_rate"
EQUIPMENT_CODES = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

# Labels whose $/mile is far from what comparable loads pay are treated as corrupted.
# In the training data the ratio "actual / expected" is empty between 0.6-0.8 and 1.6-2.0,
# so these thresholds sit inside the gap and separate normal rows (+/- ~15%) from bad ones.
LABEL_RATIO_LOW = 0.65
LABEL_RATIO_HIGH = 1.75

SEED = 42

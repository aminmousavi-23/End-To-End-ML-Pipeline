from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
SCORING = "roc_auc"        

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
MODEL_PATH = ROOT / "reports" / "final_model.joblib"
REPORTS_DIR.mkdir(exist_ok=True)

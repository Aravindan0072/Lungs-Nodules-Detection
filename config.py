from pathlib import Path

# --- FIX: GET ACTUAL CURRENT FOLDER AUTOMATICALLY ---
# This looks at where config.py is, and sets that as the root
PROJECT_ROOT = Path(__file__).resolve().parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "inceptionv3_lung_model.h5" 
CLASS_LABELS = ['malignant', 'benign', 'normal']  

TARGET_SIZE = (299, 299)  # Resize dimension

# Debug paths (This will now show the CORRECT path in your terminal)
print("\n[CONFIG] Path Verification:")
print(f"Project Root: {PROJECT_ROOT}")
print(f"Model Path: {MODEL_PATH}\n")

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
(PROJECT_ROOT / "ml_model").mkdir(exist_ok=True)
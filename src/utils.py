from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / 'data' / 'gender_dataset.csv'
MODEL_PATH = ROOT_DIR / 'models' / 'gender_model.pkl'

import pandas as pd
import pickle
from pathlib import Path

from sklearn.metrics import accuracy_score

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "gender_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "gender_model.pkl"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}. Please add gender_dataset.csv under the data folder."
    )
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Train the model before evaluating."
    )

# Load dataset
data = pd.read_csv(DATA_PATH)

X = data["name"]
y = data["gender"]

# Load model
with MODEL_PATH.open("rb") as file:
    model = pickle.load(file)

# Predict
y_pred = model.predict(X)

# Accuracy
accuracy = accuracy_score(y, y_pred)

print("Accuracy:", round(accuracy * 100, 2), "%")
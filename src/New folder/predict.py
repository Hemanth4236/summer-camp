import pickle
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "gender_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Train the model before predicting."
    )

# Load model
with MODEL_PATH.open("rb") as file:
    model = pickle.load(file)

# User input
name = input("Enter Name: ")

# Predict
prediction = model.predict([name])[0]

print("Predicted Gender:", prediction)
import pandas as pd
import pickle
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "gender_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "gender_model.pkl"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}. Please add gender_dataset.csv under the data folder."
    )

# Load dataset
data = pd.read_csv(DATA_PATH)

# Features and Target
X = data["name"]
y = data["gender"]

# Create Pipeline
model = Pipeline([
    ("vectorizer", CountVectorizer(
        analyzer="char",
        ngram_range=(2, 3)
    )),
    ("classifier", MultinomialNB())
])

# Train model
model.fit(X, y)

# Save model
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
with MODEL_PATH.open("wb") as file:
    pickle.dump(model, file)

print("Model trained successfully!")
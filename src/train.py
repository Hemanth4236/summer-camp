import pandas as pd
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline

from utils import DATA_PATH, MODEL_PATH

if not DATA_PATH.exists():
    raise FileNotFoundError(f'Dataset not found at {DATA_PATH}')

print(f'Loading dataset from {DATA_PATH}')
data = pd.read_csv(DATA_PATH)

X = data['name']
y = data['gender']

pipeline = Pipeline([
    ('vectorizer', CountVectorizer(analyzer='char', ngram_range=(2, 4))),
    ('classifier', LogisticRegression(max_iter=500))
])

pipeline.fit(X, y)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
with MODEL_PATH.open('wb') as file:
    pickle.dump(pipeline, file)

print(f'Model trained and saved to {MODEL_PATH}')

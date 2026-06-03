import pandas as pd
import pickle

from sklearn.metrics import accuracy_score, classification_report

from utils import DATA_PATH, MODEL_PATH

if not DATA_PATH.exists():
    raise FileNotFoundError(f'Dataset not found at {DATA_PATH}')
if not MODEL_PATH.exists():
    raise FileNotFoundError(f'Model not found at {MODEL_PATH}. Run train.py first.')

print(f'Loading dataset from {DATA_PATH}')
data = pd.read_csv(DATA_PATH)
X = data['name']
y = data['gender']

with MODEL_PATH.open('rb') as file:
    model = pickle.load(file)

predictions = model.predict(X)
accuracy = accuracy_score(y, predictions)
print(f'Accuracy: {accuracy * 100:.2f}%')
print('\nClassification report:')
print(classification_report(y, predictions))

import pickle
from utils import MODEL_PATH

if not MODEL_PATH.exists():
    raise FileNotFoundError(f'Model not found at {MODEL_PATH}. Run train.py first.')

with MODEL_PATH.open('rb') as file:
    model = pickle.load(file)

name = input('Enter a name to classify: ').strip()
if not name:
    raise ValueError('No name entered.')

prediction = model.predict([name])[0]
print(f'Predicted gender for "{name}": {prediction}')

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle

X = np.random.rand(100, 6)

y = np.random.randint(0, 2, 100)

model = RandomForestClassifier()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))

print("Model trained successfully without CSV!")

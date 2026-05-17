import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib

DATA_DIR = "dataset"
CATEGORIES = ["cats", "dogs"]

data = []
labels = []

for category in CATEGORIES:

    path = os.path.join(DATA_DIR, category)
    label = CATEGORIES.index(category)

    for img in os.listdir(path)[:1000]:

        img_path = os.path.join(path, img)

        try:
            image = cv2.imread(img_path)
            image = cv2.resize(image, (64, 64))
            image = image.flatten()

            data.append(image)
            labels.append(label)

        except:
            pass

X = np.array(data)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = SVC(kernel="linear")

print("Training model...")

model.fit(X_train, y_train)

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Accuracy:", accuracy)

joblib.dump(model, "model.pkl")

print("Model saved as model.pkl")
from flask import Flask, render_template, request
import numpy as np
import cv2
import joblib
from PIL import Image

app = Flask(__name__)

model = joblib.load("model.pkl")

classes = ["Cat 🐱", "Dog 🐶"]

@app.route('/', methods=['GET', 'POST'])
def home():

    prediction = None

    if request.method == 'POST':

        file = request.files['image']

        if file:

            image = Image.open(file).convert('RGB')
            image = np.array(image)

            image = cv2.resize(image, (64, 64))
            image = image.flatten().reshape(1, -1)

            result = model.predict(image)[0]

            prediction = classes[result]

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
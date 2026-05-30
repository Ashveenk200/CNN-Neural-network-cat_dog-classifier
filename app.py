from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os
import json
from datetime import datetime

app = Flask(__name__)

# =========================
# Folders
# =========================

UPLOAD_FOLDER = "static/uploads"
LOG_FOLDER = "logs"
COUNTER_FILE = "counter.json"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

# =========================
# Load CNN Model
# =========================

model = load_model("model/cat_dog_model.keras")

# =========================
# Prediction Function
# =========================

def load_counter():

    if not os.path.exists(COUNTER_FILE):

        data = {
            "visitors": 0,
            "tests": 0
        }

        with open(COUNTER_FILE, "w") as f:
            json.dump(data, f)

    with open(COUNTER_FILE, "r") as f:
        return json.load(f)


def save_counter(data):

    with open(COUNTER_FILE, "w") as f:
        json.dump(data, f, indent=4)

def predict_image(img_path):

    # Open image
    img = Image.open(img_path)

    # Resize
    img = img.resize((64, 64))

    # RGB
    img = img.convert("RGB")

    # Convert numpy
    img = np.array(img)

    # Normalize
    img = img / 255.0

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)[0][0]

    return "Dog 🐶" if prediction > 0.5 else "Cat 🐱"


# =========================
# Save Logs
# =========================

def save_logs(metadata):

    date = datetime.now().strftime("%Y-%m-%d")

    log_file = os.path.join(LOG_FOLDER, f"{date}.json")

    logs = []

    # Read old logs
    if os.path.exists(log_file):

        with open(log_file, "r") as f:

            try:
                logs = json.load(f)

            except:
                logs = []

    # Add new log
    logs.append(metadata)

    # Save logs
    with open(log_file, "w") as f:

        json.dump(logs, f, indent=4)


# =========================
# Home Route
# =========================

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    image_path = None
    metadata = None
    counter = load_counter()

    counter["visitors"] += 1

    save_counter(counter)

    if request.method == "POST":

        file = request.files["file"]

        if file:

            # Unique filename
            timestamp = datetime.now().strftime("%H%M%S")

            filename = timestamp + "_" + file.filename

            filepath = os.path.join(UPLOAD_FOLDER, filename)

            # Save uploaded image
            file.save(filepath)

            # Prediction
            prediction = predict_image(filepath)
            counter["tests"] += 1
            save_counter(counter)

            # Metadata
            img = Image.open(filepath)

            metadata = {
                "filename": filename,
                "prediction": prediction,
                "upload_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "image_size": img.size,
                "image_format": img.format
            }

            # Save logs
            save_logs(metadata)

            image_path = filepath

    return render_template(
        "index.html",
        prediction=prediction,
        image_path=image_path,
        metadata=metadata,
        total_visitors=counter["visitors"],
        total_tests=counter["tests"]
    )


# =========================
# Logs Route
# =========================

@app.route("/logs")
def logs():

    all_logs = []

    for file in sorted(os.listdir(LOG_FOLDER), reverse=True):

        if file.endswith(".json"):

            with open(os.path.join(LOG_FOLDER, file), "r") as f:

                try:

                    data = json.load(f)

                    for item in data:
                        item["log_file"] = file

                    all_logs.extend(data)

                except:
                    pass

    return render_template("logs.html", logs=all_logs)


# =========================
# Run App
# =========================

if __name__ == "__main__":

    app.run(host="0.0.0.0", port=5000, debug=True)
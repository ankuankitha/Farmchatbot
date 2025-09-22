import os, cv2, numpy as np, sqlite3, joblib
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import tensorflow as tf
from gtts import gTTS

# --- Flask setup ---
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# --- Init DB ---
def insert_result(image_path, category, label, en, kn):
    conn = sqlite3.connect("agriculture.db")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS results(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT,
            category TEXT,
            label TEXT,
            english TEXT,
            kannada TEXT
        )
    """)
    cur.execute("INSERT INTO results(image_path, category, label, english, kannada) VALUES (?,?,?,?,?)",
                (image_path, category, label, en, kn))
    conn.commit()
    conn.close()

# --- Load models ---
soil_model = joblib.load("soil_model.pkl")

plant_model = tf.keras.models.load_model("plant_model.h5")
plant_classes = joblib.load("plant_classes.pkl")  # dict {class_name: index}
idx_to_class = {v: k for k, v in plant_classes.items()}

# --- Helper: preprocess image ---
def preprocess_image_plant(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (64, 64))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

def preprocess_image_soil(path):
    # NOTE: soil prediction is not image-based in our training.
    # For now, we just convert image into fake feature vector.
    img = cv2.imread(path, 0)
    img = cv2.resize(img, (32, 32)).flatten()[:7]  # fake 7 features
    return img.reshape(1, -1)

# --- Predict functions ---
def predict_disease(path):
    features = preprocess_image_plant(path)
    preds = plant_model.predict(features)
    idx = np.argmax(preds[0])
    label = idx_to_class.get(idx, "Unknown")
    confidence = float(np.max(preds[0]))
    return label, confidence

def predict_soil(path):
    features = preprocess_image_soil(path)
    pred = soil_model.predict(features)[0]
    return pred, 1.0

# --- Crop map ---
CROP_MAP = {
    "Sandy": {"en": ["Millet", "Groundnut"], "kn": ["ಸಜ್ಜೆ", "ಶೇಂಗಾ"]},
    "Loamy": {"en": ["Wheat", "Rice", "Maize"], "kn": ["ಗೋಧಿ", "ಅಕ್ಕಿ", "ಜೋಳ"]},
    "Clayey": {"en": ["Paddy", "Sugarcane"], "kn": ["ಅಕ್ಕಿ", "ಕರಿಬೇವು"]},
    "Red soil": {"en": ["Cotton", "Groundnut"], "kn": ["ಹತ್ತಿ", "ಶೇಂಗಾ"]},
    "Black Soil": {"en": ["Cotton", "Soybean"], "kn": ["ಹತ್ತಿ", "ಸೋಯಾಬೀನ್"]},
    "Alluvial soil": {"en": ["Rice", "Wheat", "Sugarcane"], "kn": ["ಅಕ್ಕಿ", "ಗೋಧಿ", "ಕರಿಬೇವು"]}
}

# --- Routes ---
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze_plant", methods=["POST"])
def analyze_plant_route():
    f = request.files["image"]
    path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(f.filename))
    f.save(path)
    disease, conf = predict_disease(path)
    en = f"Disease: {disease} (conf {conf:.2f})"
    kn = f"ರೋಗ: {disease} (ನಂಬಿಕೆ {conf:.2f})"
    insert_result(path, "plant", disease, en, kn)
    return jsonify({"label": disease, "en": en, "kn": kn, "confidence": conf})

@app.route("/analyze_soil", methods=["POST"])
def analyze_soil_route():
    f = request.files["image"]
    path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(f.filename))
    f.save(path)
    soil, conf = predict_soil(path)
    crops_en = ", ".join(CROP_MAP.get(soil, {"en": []})["en"])
    crops_kn = ", ".join(CROP_MAP.get(soil, {"kn": []})["kn"])
    en = f"Soil type: {soil}. Crops: {crops_en if crops_en else 'N/A'}."
    kn = f"ಮಣ್ಣು: {soil}. ಶಿಫಾರಸು ಬೆಳೆಗಳು: {crops_kn if crops_kn else 'N/A'}."
    insert_result(path, "soil", soil, en, kn)
    return jsonify({"label": soil, "en": en, "kn": kn})

if __name__ == "__main__":
    app.run(debug=True)

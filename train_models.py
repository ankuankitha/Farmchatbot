# train_models.py
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# ---------------- Config ----------------
IMG_SIZE = (64, 64)   # keep small for speed
EPOCHS = 3
BATCH_SIZE = 16

SOIL_PATH = os.path.join("datasets", "soil.csv")
PLANT_PATH = os.path.join("datasets", "plant_village")


# ---------------- Soil Model ----------------
def train_soil_model():
    if os.path.exists(SOIL_PATH):
        print("\n🌱 Training Soil Model from dataset...")
        soil_data = pd.read_csv(SOIL_PATH)

        if "label" not in soil_data.columns:
            raise ValueError("Soil dataset must have a 'label' column")

        X = soil_data.drop(columns=["label"])
        y = soil_data["label"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"✅ Soil Model Accuracy: {acc:.2f}")
    else:
        print("\n🌱 Soil dataset not found. Using synthetic data...")
        # create fake dataset (N,P,K,temp,humidity,pH,rainfall)
        n_samples = 200
        X = np.random.rand(n_samples, 7) * 100
        y = np.random.choice(["Sandy", "Loamy", "Clayey"], size=n_samples)

        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X, y)

    joblib.dump(model, "soil_model.pkl")
    print("💾 Saved soil_model.pkl")


# ---------------- Plant Model ----------------
def train_plant_model():
    if os.path.exists(PLANT_PATH):
        print("\n🌿 Training Plant Disease Model from images...")

        datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)

        train_gen = datagen.flow_from_directory(
            PLANT_PATH,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
            subset="training",
        )

        val_gen = datagen.flow_from_directory(
            PLANT_PATH,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
            subset="validation",
        )

        num_classes = len(train_gen.class_indices)

        model = Sequential([
            Conv2D(16, (3,3), activation="relu", input_shape=(*IMG_SIZE, 3)),
            MaxPooling2D(2,2),
            Flatten(),
            Dense(32, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax")
        ])

        model.compile(optimizer=Adam(0.001), loss="categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

        joblib.dump(train_gen.class_indices, "plant_classes.pkl")
    else:
        print("\n🌿 Plant dataset not found. Using synthetic images...")
        num_classes = 3
        class_names = ["Healthy", "Blight", "Rust"]

        # create fake image dataset (200 samples)
        X = np.random.rand(200, *IMG_SIZE, 3)
        y = np.random.randint(0, num_classes, size=(200,))
        y_onehot = tf.keras.utils.to_categorical(y, num_classes)

        model = Sequential([
            Conv2D(16, (3,3), activation="relu", input_shape=(*IMG_SIZE, 3)),
            MaxPooling2D(2,2),
            Flatten(),
            Dense(32, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax")
        ])

        model.compile(optimizer=Adam(0.001), loss="categorical_crossentropy", metrics=["accuracy"])
        model.fit(X, y_onehot, epochs=EPOCHS, batch_size=BATCH_SIZE)

        joblib.dump({name: i for i, name in enumerate(class_names)}, "plant_classes.pkl")

    model.save("plant_model.h5")
    print("💾 Saved plant_model.h5 and plant_classes.pkl")


# ---------------- Main ----------------
def main():
    train_soil_model()
    train_plant_model()
    print("\n🎉 All models trained and saved successfully!")


if __name__ == "__main__":
    main()

"""Train an MLP on landmark data, evaluate, and export Keras + TFLite models."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from utils import GESTURES

df = pd.read_csv("data/landmarks.csv")
X = df.drop(columns="label").values.astype("float32")
y = df["label"].values.astype("int32")
n_classes = len(GESTURES)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Simple augmentation: add small Gaussian noise to training landmarks
X_tr = np.concatenate([X_tr, X_tr + np.random.normal(0, 0.02, X_tr.shape).astype("float32")])
y_tr = np.concatenate([y_tr, y_tr])

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(63,)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(n_classes, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

hist = model.fit(X_tr, y_tr, validation_split=0.2, epochs=100, batch_size=64,
                 callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])

loss, acc = model.evaluate(X_te, y_te, verbose=0)
print(f"\nTest accuracy: {acc:.4f}")
pred = model.predict(X_te).argmax(1)
print(classification_report(y_te, pred, target_names=GESTURES, labels=range(n_classes)))

cm = confusion_matrix(y_te, pred, labels=range(n_classes))
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=GESTURES, yticklabels=GESTURES, cmap="Blues")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1); plt.plot(hist.history["accuracy"], label="train"); plt.plot(hist.history["val_accuracy"], label="val"); plt.title("Accuracy"); plt.legend()
plt.subplot(1, 2, 2); plt.plot(hist.history["loss"], label="train"); plt.plot(hist.history["val_loss"], label="val"); plt.title("Loss"); plt.legend()
plt.tight_layout(); plt.savefig("training_curves.png", dpi=150)

model.save("gesture_model.keras")
tflite = tf.lite.TFLiteConverter.from_keras_model(model).convert()
open("gesture_model.tflite", "wb").write(tflite)
print("Saved gesture_model.keras, gesture_model.tflite, confusion_matrix.png, training_curves.png")

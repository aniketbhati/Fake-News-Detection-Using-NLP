"""
Trains a TF-IDF + TensorFlow (Keras) dense neural network to classify news
as real (0) or fake (1). This is the fast, lightweight model used by the
Flask dashboard by default.

Usage:
    python train_tfidf_model.py --data data/news.csv --epochs 15
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from preprocessing import clean_text

MODEL_DIR = "models"


def build_model(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main(data_path: str, epochs: int, max_features: int, batch_size: int):
    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"Loading data from {data_path} ...")
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["text", "label"])
    print(f"Loaded {len(df)} rows. Label balance:\n{df['label'].value_counts()}")

    print("Cleaning text (lemmatization, stop-word removal, tokenization)...")
    df["clean_text"] = df["text"].apply(clean_text)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(X_train_raw).toarray().astype("float32")
    X_test = vectorizer.transform(X_test_raw).toarray().astype("float32")

    print("Building and training model...")
    model = build_model(input_dim=X_train.shape[1])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    ]
    history = model.fit(
        X_train, y_train.values,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    print("Evaluating on held-out test set...")
    y_pred_prob = model.predict(X_test).ravel()
    y_pred = (y_pred_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["real", "fake"])

    print(f"\nAccuracy: {acc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(report)

    # Save model, vectorizer, and metrics
    model.save(os.path.join(MODEL_DIR, "tfidf_nn_model.keras"))
    with open(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({"accuracy": acc, "f1_score": f1}, f, indent=2)

    print(f"\nSaved model to {MODEL_DIR}/tfidf_nn_model.keras")
    print(f"Saved vectorizer to {MODEL_DIR}/tfidf_vectorizer.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/news.csv")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max_features", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    main(args.data, args.epochs, args.max_features, args.batch_size)

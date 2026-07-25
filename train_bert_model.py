"""
Fine-tunes a pretrained BERT model (bert-base-uncased) on top of TensorFlow
/Keras to classify news as real (0) or fake (1).

This is heavier than the TF-IDF model (train_tfidf_model.py) and is meant to
be run on a machine with a GPU (e.g. Google Colab) for anything beyond a
small dataset. It downloads pretrained weights from Hugging Face on first
run, so it needs internet access.

Usage:
    python train_bert_model.py --data data/news.csv --epochs 3
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from preprocessing import clean_for_bert

MODEL_DIR = "models"
CHECKPOINT = "bert-base-uncased"
MAX_LEN = 128


def encode_texts(tokenizer, texts, max_len=MAX_LEN):
    enc = tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="tf",
    )
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def build_model():
    from transformers import TFBertModel

    input_ids = tf.keras.Input(shape=(MAX_LEN,), dtype=tf.int32, name="input_ids")
    attention_mask = tf.keras.Input(shape=(MAX_LEN,), dtype=tf.int32, name="attention_mask")

    bert = TFBertModel.from_pretrained(CHECKPOINT)
    bert_output = bert(input_ids, attention_mask=attention_mask)
    pooled = bert_output.pooler_output  # [CLS] token representation

    x = tf.keras.layers.Dropout(0.3)(pooled)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs=[input_ids, attention_mask], outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main(data_path: str, epochs: int, batch_size: int):
    from transformers import BertTokenizerFast

    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"Loading data from {data_path} ...")
    df = pd.read_csv(data_path).dropna(subset=["text", "label"])
    df["clean_text"] = df["text"].apply(clean_for_bert)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    print(f"Loading tokenizer and model weights for {CHECKPOINT} ...")
    tokenizer = BertTokenizerFast.from_pretrained(CHECKPOINT)

    print("Tokenizing...")
    train_enc = encode_texts(tokenizer, X_train)
    test_enc = encode_texts(tokenizer, X_test)

    print("Building model...")
    model = build_model()

    print("Fine-tuning (this can take a while on CPU -- a GPU/Colab is recommended)...")
    model.fit(
        train_enc, y_train.values,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )

    print("Evaluating...")
    y_pred_prob = model.predict(test_enc).ravel()
    y_pred = (y_pred_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=["real", "fake"]))

    save_path = os.path.join(MODEL_DIR, "bert_fake_news")
    model.save_weights(os.path.join(save_path, "weights.h5"))
    tokenizer.save_pretrained(save_path)
    with open(os.path.join(MODEL_DIR, "bert_metrics.json"), "w") as f:
        json.dump({"accuracy": acc, "f1_score": f1}, f, indent=2)
    print(f"Saved BERT model weights + tokenizer to {save_path}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/news.csv")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    main(args.data, args.epochs, args.batch_size)

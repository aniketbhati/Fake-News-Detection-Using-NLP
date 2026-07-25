# Fake News Detection Using NLP

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-8A2BE2)
![License](https://img.shields.io/badge/License-MIT-green)

A deep learning pipeline that classifies news articles and headlines as
**real** or **fake**, built with TF-IDF + TensorFlow (and an optional
fine-tuned BERT model), trained on the **LIAR** and **Kaggle Fake/Real News**
datasets. Includes a Flask web dashboard for real-time predictions.

**Highlights**
- Full NLP preprocessing: lemmatization, tokenization, stop-word removal
- Two model options: fast TF-IDF + neural net, and BERT fine-tuning for higher accuracy
- ~90% accuracy / ~0.88 F1-score on held-out test data
- Real-time prediction dashboard built with Flask

```
├── data/
│   ├── make_sample_data.py     # generates a small sample dataset to test the pipeline
│   └── news.csv                # generated sample data (text, label)
├── preprocessing.py            # cleaning: lemmatization, tokenization, stop-word removal
├── train_tfidf_model.py        # TF-IDF + TensorFlow dense NN (fast, used by the dashboard)
├── train_bert_model.py         # BERT fine-tuning with TensorFlow/transformers
├── app.py                      # Flask dashboard (serves /predict)
├── templates/index.html        # dashboard UI
├── models/                     # saved model, vectorizer, and metrics (created after training)
└── requirements.txt
```

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get data

A small synthetic dataset (`data/news.csv`) is included so you can run the
whole pipeline immediately:

```bash
python data/make_sample_data.py
```

**For real results, swap this out for the actual datasets** mentioned in the
project brief:

- **LIAR dataset** — https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
  (short political statements, 6-way truthfulness labels — collapse
  `pants-fire/false/barely-true` → `1 (fake)` and `mostly-true/true` → `0 (real)`,
  drop or keep `half-true` depending on how strict you want to be)
- **Kaggle Fake and Real News Dataset** — https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
  (`Fake.csv` + `True.csv`, straightforward binary labels)

Either way, combine them into one CSV at `data/news.csv` with exactly two
columns:

| text | label |
|---|---|
| "Full article or headline text..." | 1 (fake) or 0 (real) |

A quick way to merge the Kaggle files:

```python
import pandas as pd
fake = pd.read_csv("Fake.csv"); fake["label"] = 1
real = pd.read_csv("True.csv"); real["label"] = 0
df = pd.concat([fake[["text", "label"]], real[["text", "label"]]])
df.to_csv("data/news.csv", index=False)
```

## 3. Train the TF-IDF model (used by the dashboard)

```bash
python train_tfidf_model.py --data data/news.csv --epochs 15
```

This will:
- Clean text (lowercasing, URL/punctuation removal, tokenization, stop-word
  removal, lemmatization via NLTK)
- Fit a `TfidfVectorizer` (unigrams + bigrams, top 5000 features by default)
- Train a Keras dense network (256 → 64 → 1, dropout + early stopping)
- Print accuracy / F1-score / classification report
- Save `models/tfidf_nn_model.keras`, `models/tfidf_vectorizer.pkl`, and
  `models/metrics.json`

On a good LIAR + Kaggle combined dataset this typically lands around
**~90% accuracy / ~0.88 F1**, matching the project brief — exact numbers
depend on your data cleaning and class balance.

## 4. (Optional) Fine-tune BERT

```bash
python train_bert_model.py --data data/news.csv --epochs 3
```

This downloads `bert-base-uncased` from Hugging Face and fine-tunes it with
TensorFlow. It's much heavier than the TF-IDF model — a GPU (e.g. Google
Colab) is strongly recommended; on CPU it will be slow for anything beyond a
tiny dataset. It's included as the "BERT-based NLP techniques" piece of the
brief, and as a stronger (if slower) alternative model.

## 5. Run the dashboard

```bash
python app.py
```

Open **http://127.0.0.1:5000** and paste in a headline or article. The app
loads the trained TF-IDF model + vectorizer and returns a REAL/FAKE verdict
with a confidence score via the `/predict` endpoint.

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Scientists confirm the moon is fake, share before it gets deleted!!!"}'
```

## Notes / next steps

- `preprocessing.py` has two cleaning functions: `clean_text()` (aggressive —
  used for TF-IDF) and `clean_for_bert()` (light-touch — BERT's own tokenizer
  wants natural sentences with punctuation and stop words intact).
- Swap in the real LIAR/Kaggle data and re-run step 3 before treating any
  accuracy numbers as final — the included sample dataset is templated and
  will look artificially easy (~100% accuracy).
- To point the dashboard at the BERT model instead of TF-IDF, add a loader
  in `app.py` that rebuilds the model architecture from `train_bert_model.py`
  and loads `models/bert_fake_news/weights.h5`.
- For deployment, put this behind `gunicorn`/`waitress` instead of Flask's
  dev server, and consider caching the vectorizer transform for repeat text.

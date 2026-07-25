"""
Text preprocessing utilities shared by both the TF-IDF and BERT pipelines.

Steps: lowercasing -> URL/punct/number cleanup -> tokenization ->
stop-word removal -> lemmatization.
"""
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def download_nltk_resources():
    """Downloads the small NLTK corpora needed for tokenizing/lemmatizing.
    Safe to call repeatedly -- it no-ops if resources already exist."""
    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for path, pkg in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


download_nltk_resources()

_STOPWORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()
_URL_RE = re.compile(r"http\S+|www\.\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(text: str) -> str:
    """Full cleaning pipeline: returns a space-joined string of clean lemmas.
    Used as the input to TF-IDF."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = _NON_ALPHA_RE.sub(" ", text)

    tokens = word_tokenize(text)
    tokens = [
        _LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in _STOPWORDS and len(tok) > 2
    ]
    return " ".join(tokens)


def clean_for_bert(text: str) -> str:
    """Lighter cleaning for transformer models -- BERT's tokenizer wants
    natural sentences, so we only strip URLs/whitespace and keep stop words,
    punctuation, and casing intact."""
    if not isinstance(text, str):
        return ""
    text = _URL_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


if __name__ == "__main__":
    sample = "BREAKING!! Scientists at http://example.com say the moon is FAKE, share this now!!!"
    print("Original:      ", sample)
    print("TF-IDF cleaned:", clean_text(sample))
    print("BERT cleaned:  ", clean_for_bert(sample))

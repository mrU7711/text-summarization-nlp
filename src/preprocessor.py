"""Text preprocessing for summarization."""

import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords


def ensure_nltk_data():
    """Download required NLTK data."""
    for resource in ["punkt", "stopwords", "punkt_tab"]:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


class TextPreprocessor:
    """Preprocess text for summarization tasks."""

    def __init__(self):
        ensure_nltk_data()
        try:
            self.stop_words = set(stopwords.words("english"))
        except Exception:
            self.stop_words = set()

    def split_sentences(self, text):
        """Split text into sentences."""
        try:
            return sent_tokenize(text)
        except Exception:
            return text.split(". ")

    def tokenize(self, text):
        """Tokenize text into words."""
        try:
            return word_tokenize(text.lower())
        except Exception:
            return text.lower().split()

    def remove_stopwords(self, tokens):
        """Remove stopwords from token list."""
        return [t for t in tokens if t not in self.stop_words and t.isalnum()]

    def clean_text(self, text):
        """Clean and normalize text."""
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"\([^)]*\)", "", text)
        return text

    def preprocess(self, text):
        """Full preprocessing pipeline."""
        text = self.clean_text(text)
        sentences = self.split_sentences(text)
        return sentences

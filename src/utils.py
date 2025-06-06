"""Utility functions for text summarization."""

import json
import re


def load_articles(filepath):
    """Load articles from JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def word_count(text):
    """Count words in text."""
    return len(text.split())


def compression_ratio(original, summary):
    """Compute compression ratio."""
    orig_len = word_count(original)
    summ_len = word_count(summary)
    if orig_len == 0:
        return 0.0
    return 1 - (summ_len / orig_len)


def truncate_text(text, max_words=500):
    """Truncate text to max words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "..."

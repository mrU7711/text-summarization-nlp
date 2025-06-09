"""Unit tests for extractive summarization."""

import pytest
from src.extractive import TextRankSummarizer


class TestTextRankSummarizer:
    def setup_method(self):
        self.summarizer = TextRankSummarizer(num_sentences=2)
        self.text = ("Machine learning is a subset of artificial intelligence. "
                     "It allows systems to learn from data. "
                     "Deep learning is a subset of machine learning. "
                     "Neural networks are the foundation of deep learning. "
                     "These technologies are transforming many industries.")

    def test_summary_not_empty(self):
        summary = self.summarizer.summarize(self.text)
        assert len(summary) > 0

    def test_summary_shorter_than_original(self):
        summary = self.summarizer.summarize(self.text)
        assert len(summary) < len(self.text)

    def test_num_sentences(self):
        summary = self.summarizer.summarize(self.text)
        num_sents = len([s for s in summary.split(". ") if s.strip()])
        assert num_sents <= 3

    def test_short_text(self):
        short = "This is a short text."
        summary = self.summarizer.summarize(short)
        assert summary == short

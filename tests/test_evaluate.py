"""Unit tests for evaluation metrics."""

import pytest
from src.evaluate import SummarizationEvaluator


class TestEvaluator:
    def setup_method(self):
        self.evaluator = SummarizationEvaluator()

    def test_perfect_match(self):
        text = "The cat sat on the mat."
        scores = self.evaluator.evaluate(text, text)
        assert scores["rouge1"]["fmeasure"] > 0.99

    def test_no_overlap(self):
        scores = self.evaluator.evaluate("hello world", "foo bar baz")
        assert scores["rouge1"]["fmeasure"] < 0.01

    def test_batch_evaluation(self):
        preds = ["hello world", "the quick brown fox"]
        refs = ["hello world test", "the quick brown"]
        avg = self.evaluator.evaluate_batch(preds, refs)
        assert "rouge1" in avg
        assert avg["rouge1"] > 0

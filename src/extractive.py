"""Extractive summarization using TextRank algorithm."""

import numpy as np
from src.preprocessor import TextPreprocessor


class TextRankSummarizer:
    """Extractive summarizer using TextRank graph-based ranking."""

    def __init__(self, num_sentences=3, damping=0.85, max_iterations=100):
        self.num_sentences = num_sentences
        self.damping = damping
        self.max_iterations = max_iterations
        self.preprocessor = TextPreprocessor()

    def _sentence_similarity(self, sent1, sent2):
        """Compute cosine similarity between two sentences."""
        tokens1 = set(self.preprocessor.remove_stopwords(self.preprocessor.tokenize(sent1)))
        tokens2 = set(self.preprocessor.remove_stopwords(self.preprocessor.tokenize(sent2)))
        if not tokens1 or not tokens2:
            return 0.0
        intersection = tokens1 & tokens2
        return len(intersection) / (np.log(len(tokens1)) + np.log(len(tokens2)) + 1e-8)

    def _build_similarity_matrix(self, sentences):
        """Build sentence similarity matrix."""
        n = len(sentences)
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    matrix[i][j] = self._sentence_similarity(sentences[i], sentences[j])
        row_sums = matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        matrix = matrix / row_sums
        return matrix

    def _textrank(self, matrix):
        """Apply TextRank algorithm to compute sentence scores."""
        n = matrix.shape[0]
        scores = np.ones(n) / n
        for _ in range(self.max_iterations):
            new_scores = (1 - self.damping) / n + self.damping * matrix.T @ scores
            if np.abs(new_scores - scores).sum() < 1e-6:
                break
            scores = new_scores
        return scores

    def summarize(self, text):
        """Generate extractive summary."""
        sentences = self.preprocessor.preprocess(text)
        if len(sentences) <= self.num_sentences:
            return " ".join(sentences)
        matrix = self._build_similarity_matrix(sentences)
        scores = self._textrank(matrix)
        ranked_indices = np.argsort(scores)[::-1][:self.num_sentences]
        selected = sorted(ranked_indices)
        return " ".join([sentences[i] for i in selected])

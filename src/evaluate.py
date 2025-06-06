"""ROUGE evaluation metrics for summarization."""

from rouge_score import rouge_scorer


class SummarizationEvaluator:
    """Evaluate summaries using ROUGE metrics."""

    def __init__(self, metrics=None):
        self.metrics = metrics or ["rouge1", "rouge2", "rougeL"]
        self.scorer = rouge_scorer.RougeScorer(self.metrics, use_stemmer=True)

    def evaluate(self, prediction, reference):
        """Compute ROUGE scores for a single prediction."""
        scores = self.scorer.score(reference, prediction)
        return {k: {"precision": v.precision, "recall": v.recall, "fmeasure": v.fmeasure}
                for k, v in scores.items()}

    def evaluate_batch(self, predictions, references):
        """Compute average ROUGE scores for a batch."""
        all_scores = {m: [] for m in self.metrics}
        for pred, ref in zip(predictions, references):
            scores = self.evaluate(pred, ref)
            for m in self.metrics:
                all_scores[m].append(scores[m]["fmeasure"])
        return {m: sum(s) / len(s) for m, s in all_scores.items()}

    def print_report(self, predictions, references):
        """Print evaluation report."""
        avg = self.evaluate_batch(predictions, references)
        print("=" * 40)
        print("Summarization Evaluation")
        print("=" * 40)
        for metric, score in avg.items():
            print(f"  {metric}: {score:.4f}")

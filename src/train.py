"""Fine-tuning pipeline for abstractive summarization."""

import json
import yaml
from src.extractive import TextRankSummarizer
from src.evaluate import SummarizationEvaluator


def run_evaluation(config_path="config/config.yaml"):
    """Run summarization evaluation on sample data."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    with open(config["data"]["sample_path"], "r") as f:
        articles = json.load(f)

    summarizer = TextRankSummarizer(
        num_sentences=config["extractive"]["num_sentences"]
    )
    evaluator = SummarizationEvaluator()

    predictions = []
    references = []
    for article in articles:
        summary = summarizer.summarize(article["text"])
        predictions.append(summary)
        references.append(article["reference_summary"])
        print(f"Title: {article['title']}")
        print(f"Summary: {summary[:100]}...")
        print()

    evaluator.print_report(predictions, references)


if __name__ == "__main__":
    run_evaluation()

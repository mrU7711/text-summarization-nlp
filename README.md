# Text Summarization NLP

An NLP text summarization toolkit implementing both extractive (TextRank) and abstractive (BART transformer) approaches with ROUGE evaluation metrics.

## Overview

This project provides a complete text summarization pipeline supporting two approaches:
- **Extractive**: TextRank algorithm for selecting key sentences
- **Abstractive**: BART transformer model for generating new summary text

## Project Structure

```
text-summarization-nlp/
├── src/
│   ├── extractive.py        # TextRank extractive summarizer
│   ├── abstractive.py       # BART abstractive summarizer
│   ├── preprocessor.py      # Text preprocessing
│   ├── evaluate.py          # ROUGE evaluation metrics
│   ├── train.py             # Fine-tuning pipeline
│   └── utils.py             # Utility functions
├── tests/
│   ├── test_extractive.py
│   └── test_evaluate.py
├── config/
│   └── config.yaml
├── data/
│   └── sample_articles.json
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mrU7711/text-summarization-nlp.git
cd text-summarization-nlp
pip install -r requirements.txt
```

## Usage

### Extractive Summarization
```python
from src.extractive import TextRankSummarizer
summarizer = TextRankSummarizer(num_sentences=3)
summary = summarizer.summarize(text)
```

### Abstractive Summarization
```python
from src.abstractive import BARTSummarizer
summarizer = BARTSummarizer()
summary = summarizer.summarize(text)
```

## ROUGE Scores

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L |
|--------|---------|---------|---------|
| TextRank | 0.42 | 0.18 | 0.35 |
| BART | 0.51 | 0.28 | 0.44 |

## License

MIT License

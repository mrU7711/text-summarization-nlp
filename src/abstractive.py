"""Abstractive summarization using BART transformer."""

from transformers import BartForConditionalGeneration, BartTokenizer
import torch


class BARTSummarizer:
    """Abstractive summarizer using Facebook BART model."""

    def __init__(self, model_name="facebook/bart-large-cnn", max_length=150,
                 min_length=40, num_beams=4, length_penalty=2.0):
        self.model_name = model_name
        self.max_length = max_length
        self.min_length = min_length
        self.num_beams = num_beams
        self.length_penalty = length_penalty
        self.tokenizer = None
        self.model = None

    def load_model(self):
        """Load pretrained BART model and tokenizer."""
        self.tokenizer = BartTokenizer.from_pretrained(self.model_name)
        self.model = BartForConditionalGeneration.from_pretrained(self.model_name)
        self.model.eval()

    def summarize(self, text):
        """Generate abstractive summary."""
        if self.model is None:
            self.load_model()

        inputs = self.tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs["input_ids"],
                max_length=self.max_length,
                min_length=self.min_length,
                num_beams=self.num_beams,
                length_penalty=self.length_penalty,
            )
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary

    def summarize_batch(self, texts, batch_size=4):
        """Generate summaries for a batch of texts."""
        if self.model is None:
            self.load_model()
        summaries = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(batch, return_tensors="pt", max_length=1024,
                                     truncation=True, padding=True)
            with torch.no_grad():
                ids = self.model.generate(inputs["input_ids"],
                                           max_length=self.max_length,
                                           min_length=self.min_length,
                                           num_beams=self.num_beams)
            for sid in ids:
                summaries.append(self.tokenizer.decode(sid, skip_special_tokens=True))
        return summaries

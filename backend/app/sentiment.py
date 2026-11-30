"""FinBERT sentiment (ProsusAI/finbert) via transformers, lazily loaded.

The model returns P(negative), P(neutral), P(positive) per text; the
stress pipeline uses P(negative) only. If the model cannot be downloaded
or loaded (no network, no RAM), callers get ModelUnavailable and the
pipeline degrades to prosody-only scoring with a visible flag — never a
fabricated sentiment.
"""
from __future__ import annotations

MODEL_ID = "ProsusAI/finbert"

_model = None
_tokenizer = None


class ModelUnavailable(Exception):
    pass


def _load():
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
        _model.eval()
        return _model, _tokenizer
    except Exception as e:  # noqa: BLE001 - surfaced as ModelUnavailable
        raise ModelUnavailable(f"FinBERT could not be loaded: {e}") from e


def finbert_probs(text: str) -> dict[str, float]:
    """{'negative': p, 'neutral': p, 'positive': p} for one text.
    Label order comes from the model config (ProsusAI/finbert is
    {0: positive, 1: negative, 2: neutral}) — never hardcoded."""
    import torch

    model, tokenizer = _load()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    probs = torch.softmax(logits, dim=-1).tolist()
    labels = [model.config.id2label[i].lower() for i in range(len(probs))]
    return {label: round(float(p), 4) for label, p in zip(labels, probs)}


def negativity_from_probs(probs: dict[str, float]) -> float:
    """Pure mapping: stress uses P(negative) only."""
    return probs["negative"]


def negativity(text: str) -> float | None:
    """P(negative) for the text, or None if the model is unavailable."""
    try:
        return negativity_from_probs(finbert_probs(text))
    except ModelUnavailable:
        return None

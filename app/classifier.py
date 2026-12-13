"""Loads the model saved by train.py and turns its output into a prediction.

Both the API and the UI use this class, so they always agree.
"""
from dataclasses import dataclass
from pathlib import Path

import joblib

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "classifier.joblib"


@dataclass(frozen=True)
class Prediction:
    category: str      # best guess, always one of the four labels
    uncertain: bool    # True when max probability < threshold
    confidence: float  # max predicted probability
    probabilities: dict


class NoteClassifier:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} not found. Run `python train.py` first.")
        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.model_name = bundle["model_name"]
        self.classes = list(self.pipeline.classes_)

    def predict(self, text: str) -> Prediction:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Note text must be a non-empty string.")
        probs = self.pipeline.predict_proba([text])[0]
        best = int(probs.argmax())
        confidence = float(probs[best])
        return Prediction(
            category=self.classes[best],
            uncertain=confidence < self.threshold,
            confidence=round(confidence, 4),
            probabilities={c: round(float(p), 4) for c, p in zip(self.classes, probs)},
        )

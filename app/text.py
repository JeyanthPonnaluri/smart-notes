"""Text preprocessing shared by training, the API and the app.

Kept as a module-level function so the saved model (joblib/pickle) can refer
to it by import path: app.text.normalize.
"""
import re

_NUMBER = re.compile(r"\d[\d,\.]*")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, turn the rupee sign into a word, and mask numbers.

    Why: the default TF-IDF tokenizer drops single symbols like "₹", which is
    a strong Money signal. Masking numbers stops "₹900" and "₹7,500" from
    becoming different, never-seen-again tokens.
    """
    text = text.lower()
    text = text.replace("₹", " rupees ")
    text = _NUMBER.sub(" num ", text)
    return _SPACES.sub(" ", text).strip()


# Fix attempt (see RESULTS.md): date/time words appear in every category and
# in out-of-scope notes, and pushed "railway station by 10 AM" towards Study.
# Removing them lowered cross-validated macro-F1, so the app does NOT use it;
# train.py still trains it as a candidate so the comparison is reproducible.
_DATE_TIME = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tonight|tomorrow|"
    r"morning|evening|night|afternoon|weekend|week|month|am|pm|num(st|nd|rd|th)?|st|nd|rd|th|"
    r"by|on|at|before|after|next|this)\b"
)


def normalize_without_dates(text: str) -> str:
    return _SPACES.sub(" ", _DATE_TIME.sub(" ", normalize(text))).strip()

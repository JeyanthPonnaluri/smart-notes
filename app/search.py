"""Search approaches over saved notes.

Each searcher has: fit(notes) and search(query) -> [(note_id, score), ...]
sorted best first. `min_score` is the cut-off below which a result is treated
as "not a real match" (the app then says "no good matches").

- KeywordSearch  : baseline, counts shared non-stop-words.
- TfidfSearch    : cosine similarity of word + character TF-IDF vectors.
- EmbeddingSearch: cosine similarity of sentence embeddings (all-MiniLM-L6-v2),
                   which can match words with similar meaning ("airport" -> "flight").
"""
import re
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from app.text import normalize

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_TOKEN = re.compile(r"[a-z0-9₹]+")


def content_words(text: str) -> set:
    """Lowercased words without stop words ("my", "the", "is", "when", "what", ...)."""
    return {w for w in _TOKEN.findall(text.lower()) if w not in ENGLISH_STOP_WORDS}


def _stem(w: str) -> str:
    # Tiny plural/verb-ending stripper so "bills" matches "bill". Deliberately simple.
    for suf in ("ing", "es", "s", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


class KeywordSearch:
    name = "keyword overlap (baseline)"
    min_score = 1.0  # at least one shared content word

    def fit(self, notes):
        self.ids = [n["id"] for n in notes]
        self.words = [{_stem(w) for w in content_words(n["text"])} for n in notes]
        return self

    def search(self, query):
        q = {_stem(w) for w in content_words(query)}
        scored = [(i, float(len(q & ws))) for i, ws in zip(self.ids, self.words)]
        return sorted(scored, key=lambda s: -s[1])


class TfidfSearch:
    name = "TF-IDF word+char cosine"
    min_score = 0.10

    def fit(self, notes):
        self.ids = [n["id"] for n in notes]
        self.vec = FeatureUnion([
            ("word", TfidfVectorizer(preprocessor=normalize, stop_words="english", sublinear_tf=True)),
            ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        texts = [n["text"] for n in notes]
        self.matrix = self.vec.fit_transform(texts) if texts else None
        return self

    def search(self, query):
        if self.matrix is None:
            return []
        sims = (self.vec.transform([query]) @ self.matrix.T).toarray()[0] / 2  # two L2-normed blocks
        return sorted(zip(self.ids, sims.astype(float)), key=lambda s: -s[1])


@lru_cache(maxsize=1)
def _load_embedding_model():
    """Load MiniLM once per process (it takes a few seconds)."""
    from sentence_transformers import SentenceTransformer  # heavy import, only when used
    return SentenceTransformer(EMBEDDING_MODEL)


class EmbeddingSearch:
    name = "sentence embeddings (MiniLM) cosine"
    # Cut-off chosen on data/search_queries.json: the best match for every
    # answerable query scored >= 0.30, the best for no-answer queries <= 0.22.
    min_score = 0.25

    def __init__(self, model=None):
        self.model = model if model is not None else _load_embedding_model()

    def embed(self, texts):
        return self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)

    def fit(self, notes, vectors=None):
        self.ids = [n["id"] for n in notes]
        self.matrix = vectors if vectors is not None else (self.embed(n["text"] for n in notes) if notes else None)
        return self

    def search(self, query):
        if self.matrix is None or len(self.ids) == 0:
            return []
        sims = self.matrix @ self.embed([query])[0]
        return sorted(zip(self.ids, sims.astype(float)), key=lambda s: -s[1])


class NoteIndex:
    """Search over whatever notes are currently saved.

    Uses EmbeddingSearch; if the embedding model cannot be loaded (e.g. no
    internet on first run), falls back to TfidfSearch so search still works.
    Embeddings are cached by note id, so only new notes get embedded.
    """

    def __init__(self, use_embeddings=True):
        self.searcher, self.fallback_reason = None, None
        if use_embeddings:
            try:
                self.searcher = EmbeddingSearch()
            except Exception as e:  # missing package, no network, ...
                self.fallback_reason = f"{type(e).__name__}: {e}"
        if self.searcher is None:
            self.searcher = TfidfSearch()
        self._cache = {}

    @property
    def name(self):
        return self.searcher.name

    def search(self, query, notes, k=5):
        """Return up to k notes scoring >= min_score, best first, each with a 'score'."""
        if not notes:
            return []
        if isinstance(self.searcher, EmbeddingSearch):
            missing = [n for n in notes if n["id"] not in self._cache]
            if missing:
                for n, v in zip(missing, self.searcher.embed(n["text"] for n in missing)):
                    self._cache[n["id"]] = v
            self.searcher.fit(notes, vectors=np.stack([self._cache[n["id"]] for n in notes]))
        else:
            self.searcher.fit(notes)
        by_id = {n["id"]: n for n in notes}
        ranked = self.searcher.search(query)
        return [{**by_id[i], "score": round(s, 3)} for i, s in ranked[:k] if s >= self.searcher.min_score]

    def forget(self, note_id):
        self._cache.pop(note_id, None)

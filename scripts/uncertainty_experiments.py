"""Experiments behind the "uncertain" design choices (reported in RESULTS.md).

    python scripts/uncertainty_experiments.py

1. Does regularisation strength C change how well max-probability separates
   out-of-scope notes from validation notes?  (C=1 vs C=10 vs C=100)
2. Is nearest-neighbour similarity to the training notes a better signal?
3. Does adding a 5th "Other" class trained on HALF of the out-of-scope notes
   catch the other (held-out) half?

AUC here = probability that a random out-of-scope note looks less confident
than a random validation note (0.5 = no better than chance, 1.0 = perfect).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.text import normalize  # noqa: E402

warnings.filterwarnings("ignore")
LABELS = ["Study", "Money", "Travel", "Shopping"]
tr = pd.read_csv(ROOT / "data/train.csv")
va = pd.read_csv(ROOT / "data/validation.csv")
oo = pd.read_csv(ROOT / "data/out_of_scope_examples.csv")
is_oos = np.r_[np.zeros(len(va)), np.ones(len(oo))]


def model(C, class_weight=None):
    feats = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])
    return Pipeline([("tfidf", feats), ("clf", LogisticRegression(alpha=1 / C, max_iter=5000, random_state=42,
                                                                   class_weight=class_weight))])


print("1) Max-probability as the uncertainty signal, by regularisation strength")
print(f"   {'C':>4} {'val F1':>7} {'median max-p val':>17} {'median max-p OOS':>17} {'AUC':>5}")
for C in [1, 10, 100]:
    m = model(C).fit(tr.text, tr.category)
    pv, po = m.predict_proba(va.text).max(1), m.predict_proba(oo.text).max(1)
    print(f"   {C:>4} {f1_score(va.category, m.predict(va.text), average='macro'):7.3f} "
          f"{np.median(pv):17.2f} {np.median(po):17.2f} {roc_auc_score(is_oos, -np.r_[pv, po]):5.2f}")

print("\n2) Nearest-neighbour similarity to training notes (C=10 features)")
m = model(10).fit(tr.text, tr.category)
vec = m.named_steps["tfidf"]
Xt = vec.transform(tr.text)
nn = lambda texts: ((vec.transform(texts) @ Xt.T).toarray() / 2).max(1)  # noqa: E731
print(f"   AUC = {roc_auc_score(is_oos, -np.r_[nn(va.text), nn(oo.text)]):.2f} "
      f"(max-probability AUC with the same model: "
      f"{roc_auc_score(is_oos, -np.r_[m.predict_proba(va.text).max(1), m.predict_proba(oo.text).max(1)]):.2f})")

print("\n3) 5th 'Other' class trained on 6 out-of-scope notes, tested on the other 6 (3 random splits, C=10)")
rng = np.random.RandomState(0)
for split in range(3):
    idx = rng.permutation(len(oo))
    fit_i, hold_i = idx[:6], idx[6:]
    m5 = model(10, class_weight="balanced").fit(
        pd.concat([tr.text, oo.text.iloc[fit_i]]), list(tr.category) + ["Other"] * len(fit_i))
    other = list(m5.classes_).index("Other")
    caught = (m5.predict_proba(oo.text.iloc[hold_i]).argmax(1) == other).mean()
    val_hit = (m5.predict_proba(va.text).argmax(1) == other).mean()
    print(f"   split {split}: held-out out-of-scope predicted Other {caught:.0%}, validation predicted Other {val_hit:.0%}")

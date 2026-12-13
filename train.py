"""Train and evaluate the note classifier.

    python train.py

1. Baselines: majority label, and hand-written keyword rules.
2. Candidate ML models (TF-IDF + logistic regression variants), compared with
   5-fold cross-validation on TRAINING data only. The best CV macro-F1 wins.
3. The winner is refit on all of train.csv and evaluated once on validation.csv.
4. The "uncertain" threshold is swept on validation + out-of-scope notes.
5. Saves models/classifier.joblib (loaded by the API) and reports/*.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from app.text import normalize, normalize_without_dates

SEED = 42
LABELS = ["Study", "Money", "Travel", "Shopping"]
ROOT = Path(__file__).parent
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"

# Regularisation strength. sklearn 1.10 uses alpha = 1/C. We tried C=1 first:
# with 156 examples it squashes every probability towards 0.25 (validation
# median max-probability 0.44), so a confidence threshold cannot separate
# in-scope from out-of-scope notes. C=10 keeps CV macro-F1 the same but
# gives confident notes clearly higher probabilities.
C = 10.0

# Threshold rule: among thresholds that flag at most MAX_VAL_FLAG_RATE of the
# (in-scope) validation notes, pick the one maximising
# (share of out-of-scope notes flagged) - (share of validation notes flagged).
# A badge on more than ~1 in 5 normal notes would be ignored by users.
# Only flag counts are used here, never validation labels.
MAX_VAL_FLAG_RATE = 0.20


# ---------------------------------------------------------------- baselines
KEYWORDS = {
    "Study": ["exam", "test", "assignment", "study", "revise", "chapter", "lecture", "course", "quiz", "professor", "homework"],
    "Money": ["pay", "bill", "bank", "savings", "rent", "₹", "budget", "insurance", "salary", "invest", "transfer"],
    "Travel": ["flight", "train", "hotel", "trip", "ticket", "booking", "itinerary", "bus", "airport", "visa", "station"],
    "Shopping": ["buy", "order", "purchase", "return", "shop", "cart", "deliver", "groceries"],
}


def keyword_baseline(texts):
    """Most keyword hits wins; ties/no hits fall back to the majority class (Study)."""
    preds = []
    for t in texts:
        t = t.lower()
        scores = {lab: sum(k in t for k in kws) for lab, kws in KEYWORDS.items()}
        best = max(scores, key=scores.get)
        preds.append(best if scores[best] > 0 else "Study")
    return preds


# ---------------------------------------------------------------- candidates
def make_candidates():
    def lr():
        return LogisticRegression(alpha=1.0 / C, max_iter=5000, random_state=SEED)

    def word(pre=normalize):
        return TfidfVectorizer(preprocessor=pre, ngram_range=(1, 2), sublinear_tf=True)

    def char(pre=normalize):
        return TfidfVectorizer(preprocessor=pre, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)

    return {
        # v0: plain sklearn defaults, no custom preprocessing (drops the "₹" sign)
        "v0 word-unigram TF-IDF, raw text": Pipeline([("tfidf", TfidfVectorizer()), ("clf", lr())]),
        "v1 word 1-2gram TF-IDF, normalized": Pipeline([("tfidf", word()), ("clf", lr())]),
        # v2: add character n-grams so unseen word forms ("examination", "headphone")
        # still share pieces with training words ("exam", "headphones").
        "v2 word+char TF-IDF, normalized": Pipeline(
            [("tfidf", FeatureUnion([("word", word()), ("char", char())])), ("clf", lr())]
        ),
        # v3 = fix attempt for the "railway station by 10 AM -> Study" mistake:
        # drop date/time words, which carry no category information.
        "v3 = v2 + date/time words removed": Pipeline(
            [("tfidf", FeatureUnion([("word", word(normalize_without_dates)),
                                     ("char", char(normalize_without_dates))])), ("clf", lr())]
        ),
    }


def scores(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=LABELS), 4),
    }


def flag_rate(max_probs, threshold):
    return float(np.mean(np.asarray(max_probs) < threshold))


def top_features(model, text, label, k=6):
    """Features in this note that pushed hardest towards `label` (tfidf * coefficient)."""
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform([text]).toarray()[0]
    names = vec.get_feature_names_out()
    contrib = x * clf.coef_[list(clf.classes_).index(label)]
    idx = np.argsort(contrib)[::-1][:k]
    return [(names[i], round(float(contrib[i]), 3)) for i in idx if contrib[i] > 0]


def main():
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "validation.csv")
    oos = pd.read_csv(DATA / "out_of_scope_examples.csv")
    print(f"train={len(train)} validation={len(val)} out_of_scope={len(oos)}  "
          f"(scikit-learn {sklearn.__version__}, seed {SEED}, logistic regression C={C:g})\n")

    results = {}

    # ---- baselines (no training on validation, obviously)
    maj = DummyClassifier(strategy="most_frequent").fit(train.text, train.category)
    results["Baseline: majority label"] = {"validation": scores(val.category, maj.predict(val.text))}
    results["Baseline: keyword rules"] = {"validation": scores(val.category, keyword_baseline(val.text))}

    # ---- model selection by cross-validation on TRAIN only.
    # Group near-duplicates (same text once numbers are masked) so they never
    # sit on both sides of a fold, which would inflate CV scores.
    groups = train.text.map(normalize)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = make_candidates()
    for name, pipe in candidates.items():
        cv_pred = cross_val_predict(pipe, train.text, train.category, cv=cv, groups=groups)
        pipe.fit(train.text, train.category)
        results[name] = {"cv_train": scores(train.category, cv_pred),
                         "validation": scores(val.category, pipe.predict(val.text))}

    best_name = max(candidates, key=lambda n: results[n]["cv_train"]["macro_f1"])
    model = candidates[best_name]  # already fit on full train.csv

    print(f"{'Approach':48} {'CV acc':>7} {'CV F1':>7} | {'Val acc':>7} {'Val F1':>7}")
    for name, r in results.items():
        cv_s = r.get("cv_train")
        cv_txt = f"{cv_s['accuracy']:7.3f} {cv_s['macro_f1']:7.3f}" if cv_s else f"{'-':>7} {'-':>7}"
        mark = "  <- selected (best CV macro-F1)" if name == best_name else ""
        print(f"{name:48} {cv_txt} | {r['validation']['accuracy']:7.3f} {r['validation']['macro_f1']:7.3f}{mark}")

    # ---- detailed validation report for the selected model
    val_proba = model.predict_proba(val.text)
    classes = list(model.classes_)
    val_pred = [classes[i] for i in val_proba.argmax(1)]
    val_max = val_proba.max(1)
    print(f"\nSelected model on validation:\n{classification_report(val.category, val_pred, labels=LABELS, digits=3)}")
    cm = pd.DataFrame(confusion_matrix(val.category, val_pred, labels=LABELS),
                      index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS])
    print(cm.to_string(), "\n")

    wrong = [(t, y, p, m) for t, y, p, m in zip(val.text, val.category, val_pred, val_max) if y != p]
    print(f"Validation mistakes: {len(wrong)}")
    for t, y, p, m in wrong:
        print(f"  [{y} -> {p}, p={m:.2f}] {t}")
        print(f"      pushed towards {p}: {top_features(model, t, p)}")

    # ---- uncertainty threshold sweep
    oos_max = model.predict_proba(oos.text).max(1)
    sweep = []
    for thr in np.round(np.arange(0.30, 0.81, 0.025), 2):
        sweep.append({"threshold": float(thr),
                      "oos_flagged": round(flag_rate(oos_max, thr), 3),
                      "val_flagged": round(flag_rate(val_max, thr), 3),
                      "val_wrong_flagged": sum(1 for (_, _, _, m) in wrong if m < thr)})
    # max() keeps the first (lowest) threshold on ties: fewer false alarms.
    allowed = [s for s in sweep if s["val_flagged"] <= MAX_VAL_FLAG_RATE]
    threshold = max(allowed, key=lambda s: s["oos_flagged"] - s["val_flagged"])["threshold"]

    print(f"\nUncertainty sweep (uncertain = max probability < threshold)")
    print(f"{'thr':>5} {'OOS flagged':>12} {'Val flagged':>12} {'Val mistakes flagged':>21}")
    for s in sweep:
        mark = "  <- chosen" if s["threshold"] == threshold else ""
        print(f"{s['threshold']:5.2f} {s['oos_flagged']:12.0%} {s['val_flagged']:12.0%} "
              f"{s['val_wrong_flagged']:>14}/{len(wrong)}{mark}")

    print("\nOut-of-scope notes:")
    for t, p, m in zip(oos.text, model.predict(oos.text), oos_max):
        print(f"  {'UNCERTAIN' if m < threshold else 'confident'} {p:9} p={m:.2f}  {t}")

    # ---- save artefacts
    joblib.dump({"pipeline": model, "threshold": threshold, "labels": LABELS, "model_name": best_name,
                 "sklearn_version": sklearn.__version__}, MODELS / "classifier.joblib")
    pd.DataFrame({"text": val.text, "category": val.category, "predicted": val_pred,
                  "max_prob": val_max.round(4), "uncertain": val_max < threshold}
                 ).to_csv(REPORTS / "validation_predictions.csv", index=False)
    (REPORTS / "metrics.json").write_text(json.dumps(
        {"selected_model": best_name, "threshold": threshold, "results": results, "sweep": sweep}, indent=2))
    print(f"\nSaved models/classifier.joblib (threshold={threshold}) and reports/.")


if __name__ == "__main__":
    main()

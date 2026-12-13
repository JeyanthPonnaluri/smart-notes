# RESULTS

All numbers below are printed by the commands listed with them. Re-running gives the same output
(fixed seed, deterministic models).

## Dataset and training

- Training rows: 156 (Study 48, Travel 39, Money 36, Shopping 33)
- Validation rows: 50 (Study 15, Travel 13, Money 11, Shopping 11)
- Command that reproduces these numbers: `python train.py`
  (the same validation numbers through the live API: `python scripts/eval_via_api.py`)
- Baselines: (a) always predict the most frequent label (`Study`); (b) hand-written keyword rules
  (most keyword hits wins, see `KEYWORDS` in `train.py`).
- Trained model: TF-IDF features → multinomial logistic regression (scikit-learn), `C = 10`.
  Features = word 1–2-grams **plus** character 2–5-grams (`char_wb`), on text that is lowercased,
  with `₹` turned into the word `rupees` and every number replaced by `num` (`app/text.py`).
- Model selection: 5-fold `StratifiedGroupKFold` cross-validation **on train.csv only**. Notes that are
  identical after masking numbers (e.g. "Move ₹900…" / "Move ₹1,200…") are kept in the same fold,
  so CV is not inflated by near-duplicates. The candidate with the best CV macro-F1 is saved.
  Validation scores are printed for every candidate but never used to choose.
- Versions: Python 3.15, scikit-learn 1.10.0 (full list in `requirements.txt`), `random_state=42`.

## Metrics (validation dataset only)

| Approach | CV macro-F1 (train) | Val accuracy | Val macro-F1 |
| --- | ---: | ---: | ---: |
| Baseline: majority label | – | 0.300 | 0.115 |
| Baseline: keyword rules | – | 0.660 | 0.654 |
| v0 word unigram TF-IDF, raw text | 0.926 | 0.720 | 0.748 |
| v1 word 1–2-gram TF-IDF, normalized | 0.954 | 0.640 | 0.666 |
| **v2 word + character TF-IDF, normalized (used in the app)** | **0.967** | **0.880** | **0.883** |
| v3 = v2 + date/time words removed (fix attempt, see below) | 0.953 | 0.820 | 0.824 |

What improved: character n-grams were the big step (+0.22 macro-F1 over v1). Validation notes are mostly
*paraphrases* of training notes ("examination" vs "exam", "settled" vs "pay"), so whole-word
features often see nothing they know; character pieces still overlap.

Selected model, per category on validation:

| | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Study | 0.833 | 1.000 | 0.909 | 15 |
| Money | 1.000 | 0.818 | 0.900 | 11 |
| Travel | 0.769 | 0.769 | 0.769 | 13 |
| Shopping | 1.000 | 0.909 | 0.952 | 11 |

Confusion matrix (rows = true, columns = predicted):

| | Study | Money | Travel | Shopping |
| --- | ---: | ---: | ---: | ---: |
| **Study** | 15 | 0 | 0 | 0 |
| **Money** | 0 | 9 | 2 | 0 |
| **Travel** | 3 | 0 | 10 | 0 |
| **Shopping** | 0 | 0 | 1 | 10 |

## Error analysis

The model makes 6 validation mistakes, which are **3 distinct mistakes** (the others differ only in a time or day).
`train.py` prints each mistake with the features that pushed it (TF-IDF value × class coefficient).

| Note | Expected | Predicted (prob.) | Reason |
| --- | --- | --- | --- |
| I must reach the railway station by 10 AM. (also "by 2 PM", "by 8 AM") | Travel | Study (0.65) | Time words, not travel words, decide it |
| Put snacks and cleaning items in the cart. | Shopping | Travel (0.38) | No content word was ever seen in training |
| Check the credit card balance on Sunday. (also "on the 25th") | Money | Travel (0.41) | "check the" only appears in Travel training notes |

**Evidence**

1. *Railway station → Study.* Strongest features for Study: `am` / `num am` (0.137 each), `by` (0.126).
   In train.csv, `AM`/`PM` occur in 8 Study notes vs 4 Travel notes, and `by` in 4 Study + 4 Money notes
   and 0 Travel notes. "railway"/"station" occur in only **one** training note, so the content words are
   too weak to win. The model learned "times of day → exams/classes", which is a dataset accident.
2. *Cart → Travel.* "snacks", "cleaning", "items" and "cart" appear in **zero** training notes. The only
   known word with weight is `in` (0.389 towards Travel), because "in" appears in 4 training notes, all Travel
   ("Book a hotel in Mumbai for Saturday.", …). The nearest training notes are Shopping ("Buy groceries including rice…", cosine 0.19),
   but too weakly. Probability is spread out (Travel 0.38, Shopping 0.31), so the note **is flagged uncertain**,
   which is the right behaviour for a note the model has no vocabulary for.
3. *Credit card balance → Travel.* `check the` (0.183) and `check` (0.157) push Travel: "check the" appears
   in 4 training notes, all Travel ("Check the train departure time for Delhi.", …). "credit" and "card" never appear in training;
   "balance" appears once. Nearest training note is "Arrange a cab to the airport on Sunday" (Travel, 0.30),
   ahead of two Money notes (0.29, 0.28). Money still gets 0.35, so this is a near-tie that is also flagged
   uncertain ("on the 25th" version).

**A difficult out-of-scope example:** "Doctor's appointment on Tuesday at 4 PM." is predicted **Study with
0.76 confidence**, so it is not flagged. It has the same "day + time" shape as exam notes ("My biology exam starts
at 10 AM on the 25th"), the same bias as mistake 1.

## What I tried to fix, and whether it worked

- **Change:** mistakes 1 and the doctor's-appointment example show date/time words ("am", "pm", "by",
  weekdays, "tonight", …) acting as category signals. Fix v3 removes them before vectorising
  (`normalize_without_dates` in `app/text.py`).
- **How measured:** the same 5-fold grouped CV on train.csv; validation was not used to decide.
- **Result: it did not help.** CV macro-F1 dropped 0.967 → 0.953 (validation, checked afterwards: 0.883 → 0.824).
  Likely why: in this training set the time words *do* carry real signal ("Complete the history homework by
  Monday.", "Attend the Python tutorial at 8 AM." are typical Study notes), and removing "on/at/by/next" also
  removes useful context such as "due next Wednesday".
  The better fix is more varied Travel notes with times in them, i.e. data, not preprocessing. v3 stays in
  `train.py` as a candidate so this comparison is reproducible, but it is not selected.
- An earlier change that **did** help, also chosen by CV: adding character n-grams (v1 → v2, CV 0.954 → 0.967).

## Search evaluation

- Query file and command: `data/search_queries.json`, `python scripts/eval_search.py`
- 21 queries over the 12 starter notes: 18 have expected notes, **9 of which share no content word with their
  target** (the script checks this itself, using scikit-learn's English stop-word list), and 3 have **no**
  correct answer ("dentist appointment", "call grandma", "gym workout plan") to test "no good match".

| Search approach | Hit rate @3 | Hit rate @1 | Hit @3 after relevance cut-off | No-overlap queries hit @3 | No-answer queries → empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keyword overlap (baseline) | 56% | 56% | 56% | 1/9 | 3/3 |
| TF-IDF word + char cosine | 89% | 78% | 72% | 7/9 | 2/3 |
| **Sentence embeddings, all-MiniLM-L6-v2 (used in the app)** | **100%** | **89%** | **100%** | **9/9** | **3/3** |

- **Approach used in the app, and why:** embeddings. They are the only approach that finds notes by meaning
  ("airport" → flight, "groceries" → rice/eggs, "monthly housing payment" → rent). The model runs on a laptop
  CPU: about 4 ms per query over the starter notes once the model has loaded. If the model cannot be loaded, the app falls
  back to TF-IDF search.
- **Relevance cut-off:** results scoring below 0.25 cosine are hidden, and the app says "No good matches".
  It was chosen on this same query set: every answerable query's best match scored ≥ 0.295 and every no-answer
  query's best match ≤ 0.22. Because it was tuned on the test set itself, the 100% / 3-of-3 are optimistic.
- **Queries that still fail:**
  - *"dentist appointment"* (no correct answer) **wrongly returns "Call grandma this weekend" (score 0.275)**
    once that note is saved. The query and the note only share the idea of a personal appointment. The cut-off
    sits in a narrow gap (0.22 vs 0.295) that a new note can easily cross. Raising it to 0.30 would hide the
    correct result for "what do I need to buy?" (N012 at 0.295).
  - *"what do I need to buy?"* finds N012 (groceries, 0.295) but **N004 "Buy a new laptop stand" scores only
    0.21 and is hidden** by the cut-off, although "buy" is literally in it. Embeddings score whole-sentence meaning,
    and a laptop-stand note is not "about" needing to buy things.
  - *"assignment deadline"* ranks N001 (the Python test) first and the expected N005 (assignment) third:
    hit@3 passes, hit@1 fails.

## Notes that fit no category

- **How `uncertain` is decided:** `uncertain = max predicted probability < 0.40`, using the trained model's
  `predict_proba` (no keyword list). The API always returns the best-guess category as well.
- **How the threshold was chosen:** `train.py` sweeps thresholds 0.30–0.80, counts how many out-of-scope notes and
  how many validation notes get flagged (flag counts only, not validation labels), and picks the threshold that
  maximises (out-of-scope flagged − validation flagged) **among thresholds that flag at most 20% of validation
  notes**. Without that cap the best difference is at 0.60, which flags 46% of normal notes, and a badge on half
  of all notes would be ignored.
- **Did you train on `out_of_scope_examples.csv`?** Not in the final model. I tested a 5th "Other" class trained on
  6 of the 12 notes and evaluated it on the other 6 (`python scripts/uncertainty_experiments.py`, 3 random splits):
  it caught 17%, 0% and 0% of the held-out notes. Six examples of "everything else" (pets, chores, health…) don't
  generalise. Since that model is not used, all 12 out-of-scope notes were only used for measuring and for the threshold.

| Setting | Out-of-scope notes flagged | Validation notes flagged | Validation mistakes flagged |
| --- | ---: | ---: | ---: |
| **Chosen: threshold 0.40** | **5/12 (42%)** | **7/50 (14%)** | 2/6 |
| Alternative: 0.35 | 2/12 (17%) | 1/50 (2%) | 0/6 |
| Alternative: 0.50 | 7/12 (58%) | 18/50 (36%) | 3/6 |
| Alternative: 0.60 (best difference, no cap) | 11/12 (92%) | 23/50 (46%) | 3/6 |

- **Why this trade-off:** a flag on 1 in 7 normal notes is still informative; one on almost every second note is not.
  Of the 7 validation notes flagged at 0.40, 2 are real mistakes (cart, credit card) and the rest are genuinely
  unusual phrasings ("My internet bill needs to be settled…", "Our return journey from Jaipur…").
- **Other things I tried** (`python scripts/uncertainty_experiments.py`). AUC = how well a signal ranks out-of-scope
  notes below validation notes (0.5 = chance):

| Signal | AUC |
| --- | ---: |
| Max probability, C = 1 | 0.67 |
| **Max probability, C = 10 (used)** | **0.74** |
| Max probability, C = 100 | 0.74 |
| Nearest-neighbour cosine to training notes | 0.55 |

  At C = 1 (the scikit-learn default) all probabilities are squashed towards 0.25: the median max-probability is
  0.44 for in-scope notes vs 0.38 for out-of-scope notes, so no threshold separates them. This was my first version,
  and its "chosen" threshold flagged nothing at all. C = 10 has the same CV macro-F1 (0.967 vs 0.968) and spreads
  the two groups apart (0.62 vs 0.43).
- **Honest summary:** detection is weak. It catches clearly unfamiliar notes ("Call grandma", "Drink more water")
  but not out-of-scope notes that *look* like a category, such as "Doctor's appointment on Tuesday at 4 PM"
  (looks like an exam) or "Take the trash out on Thursday night" (0.59).

## What I would improve next

- **More varied training data**: Travel notes with times, Money notes about cards, Shopping notes with "cart".
  All three distinct mistakes are vocabulary gaps.
- **A dedicated out-of-scope signal**: e.g. combine max-probability with sentence-embedding similarity to the
  training notes, or collect ~100 real out-of-scope notes so an "Other" class can actually learn.
- **Search**: a hybrid score (embeddings + keyword overlap) would fix "what do I need to buy?" missing the note
  that literally says "Buy". Tune the cut-off on a separate query set.
- Calibrate probabilities (e.g. `CalibratedClassifierCV`) so that "0.40" means the same thing across categories.

## Limitations

- This small dataset is synthetic and cannot demonstrate real-world reliability on all kinds of notes.
- **How much do I trust the validation score?** Only roughly. 50 notes means one note = 2 points of accuracy, and the
  6 mistakes are really 3 patterns repeated with different times or days. A different 50 notes could easily give
  anything from ~0.80 to ~0.95.
- Cross-validation on train.csv is over-optimistic (0.967 vs 0.883 on validation, and for v1 0.954 vs 0.666),
  because training notes are templated variants of each other while validation notes are paraphrases. Grouping
  number-only duplicates in CV removes some of this, but not all (templates also vary city and day names).
- The uncertainty threshold and the search cut-off were both chosen on the same data they are reported on,
  so those numbers are optimistic too.
- English only. Notes in other scripts are accepted without errors, but the model has no features for them:
  "कल परीक्षा है" (Hindi, "exam tomorrow") and "明天考试" both get the same flat guess (Shopping, 0.30) and are
  flagged uncertain. Spanish "Mañana tengo examen de física" gets Study (0.40) unflagged, only through
  shared character pieces ("exam").

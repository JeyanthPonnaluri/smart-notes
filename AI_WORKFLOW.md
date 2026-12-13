# AI_WORKFLOW

## 1. Tools

- **Claude Code** (Anthropic's CLI coding agent) for reading the assessment pack, planning, writing code,
  running experiments, and drafting documentation.
- Python 3.15 venv, scikit-learn, FastAPI, sentence-transformers, pytest. No paid APIs; nothing at runtime
  calls an LLM. The classifier is a scikit-learn model trained by `train.py`.

How I worked: I asked for a requirements breakdown first, then split the work into three days
(1: model + `/classify` + tests, 2: app + storage + search + evaluation, 3: results + docs + clean-install check).
After each step I ran the code myself and checked the printed numbers before moving on.

## 2. One delegated task

First prompt (with the invitation email pasted above it), as I wrote it:

> frst be an expert in product developer , and find out what they asked and what we need to build

The answer was a requirements breakdown of all the pack files (Parts A–F, API rules, what the graders re-run)
and a 3-day plan. I kept the plan and the single-server architecture (FastAPI serves both `/classify` and the
HTML UI, so there is only one thing to start). Then:

> yes build the day 1

**What I kept:** the training script structure (baselines → CV model selection → validation report → threshold
sweep → save), the shared `normalize()` function, and the strict input validation for `/classify`.
**What changed after checking the output:** the first trained model was not good enough for the "uncertain"
requirement (see 3), so the regularisation and the threshold rule were changed, and a fix attempt (v3) was added
and then rejected based on cross-validation.

## 3. Problems caught

### a) The "uncertain" flag did nothing (main one)

- **Symptom:** the first `python train.py` run printed a threshold sweep where every out-of-scope note scored
  0.30–0.56 max-probability, about the same as normal validation notes. The rule "highest threshold flagging
  ≤ 10% of validation notes" picked 0.30, which flagged **0 of 12** out-of-scope notes, including "Call grandma
  this weekend", the example in the task itself. The model looked fine on accuracy, so this was only visible
  in the sweep.
- **Cause:** the initial model used scikit-learn's default `C = 1`. With 156 training notes that much
  regularisation squashes all probabilities towards 0.25, so confidence carries almost no information.
- **How the fix was proven:** `python scripts/uncertainty_experiments.py` compares settings with the same metric.
  The AUC for separating out-of-scope from validation notes goes from 0.67 (C = 1) to 0.74 (C = 10), with
  median max-probability 0.62 vs 0.43 instead of 0.44 vs 0.38. CV macro-F1 stays the same (0.968 → 0.967).
  After the change, `scripts/eval_via_api.py` shows 5/12 out-of-scope notes flagged vs 7/50 validation notes,
  and `pytest` has a test that "Call grandma this weekend." returns `uncertain: true`.
- Also tested and **rejected** with numbers: an extra "Other" class trained on 6 out-of-scope notes caught only
  0–17% of the other 6, and nearest-neighbour similarity gave AUC 0.55.

### b) The AI draft of RESULTS.md quoted training examples that don't exist

- **Symptom:** the error-analysis draft said "check the" appears in training notes like *"Check the train
  schedule…"* and "in" in notes like *"hotel in Goa"*. Neither sentence is in `train.csv`.
- **How I caught it:** I grepped `data/train.csv` for each quoted phrase before accepting the document. The real
  notes are "Check the train departure time for Delhi." and "Book a hotel in Mumbai for Saturday." The *counts*
  in the draft (4 notes, all Travel) were right; the example sentences were made up.
- **Fix:** replaced them with the real rows. Lesson: generated analysis can sound specific and still be invented,
  so every quoted example and number in RESULTS.md now comes from a command listed in that file.

### c) Smaller ones

- scikit-learn 1.10 deprecates `C` in `LogisticRegression` (warnings on every fit). Switched to `alpha = 1/C`
  and checked the metrics were unchanged.
- The search relevance cut-off (0.25) was chosen on the 12 starter notes. In a manual end-to-end test, the query
  "dentist appointment" returned the newly saved note "Call grandma this weekend" (0.275). I kept the cut-off
  because raising it hides a correct result, and documented it as a failing query in RESULTS.md.
- Tests took 28 s because every test reloaded the embedding model. Cached the model once per process
  (`lru_cache`), and the run dropped to about 4 s with all tests still passing.

## Time spent

<!-- TODO: replace with your own estimate -->
About X hours over 3 days.

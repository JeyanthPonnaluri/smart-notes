# Smart Notes Assistant

Save short notes, have them classified into `Study` / `Money` / `Travel` / `Shopping` by a model trained in this
repo, see an **Uncertain** badge when the model is not confident (e.g. "Call grandma this weekend"), filter them,
and search them by keyword or meaning.

- Model results, error analysis, search evaluation, uncertainty trade-off: **[RESULTS.md](RESULTS.md)**
- How AI tools were used and what was checked: **[AI_WORKFLOW.md](AI_WORKFLOW.md)**
- Diagrams (open in a browser): [architecture](docs/diagrams/architecture.html) ·
  [training and classification flow](docs/diagrams/technical-flow.html) ·
  [save and search sequence](docs/diagrams/working-sequence.html)

Everything runs locally: no API keys, no paid services, no GPU.

**Live demo:** https://smart-notes-5sk7.onrender.com (free Render instance: the first request after 15 idle minutes takes about a minute; see [Deployed version](#deployed-version-render)).

## Setup (Python 3.12 or newer; developed and tested on 3.15)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

```bash
python train.py                    # optional: a trained model is already in models/
uvicorn app.main:app --port 8000   # starts the UI and the API together
```

- **Landing page:** http://localhost:8000/ (click **Open the app**)
- **The app:** http://localhost:8000/app
- **Log in / sign up:** http://localhost:8000/login (only active when Supabase is configured)
- **Classify endpoint:** `POST http://localhost:8000/classify`

```bash
curl -X POST http://localhost:8000/classify -H 'Content-Type: application/json' \
  -d '{"text":"Pay my electricity bill tomorrow."}'
# {"category":"Money","uncertain":false,"confidence":0.8928}
```

There is only one server: the same FastAPI process serves the UI page, the note routes and `/classify`, and they
use the same loaded model file (`models/classifier.joblib`).

**First start:** the search model `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) is downloaded from Hugging Face
once and cached. Startup then takes a few seconds. Without internet, the server still starts, prints a warning,
and uses TF-IDF search instead. (A harmless "unauthenticated requests to the HF Hub" message may appear; no token is needed.)

### Load the sample notes (N001–N012)

Click **Load sample notes** in the UI, or run (server running or not):

```bash
python -m app.load_starter
```

Running it twice adds nothing; existing IDs are skipped. Notes you add get IDs `U0001`, `U0002`, …, so they never
clash with `N001`–`N012`, and an ID is never reused after a delete.

### Saved data

Notes live in `notes.db` (SQLite) in the project folder, so they survive restarts. Each note keeps its ID, text,
category, uncertain flag and confidence. Delete `notes.db` to start empty, or set `NOTES_DB=/path/to/file.db`.

### Optional: user logins with Supabase

**Off by default.** Without configuration the app has no login, which is how the assessment is meant to run.
To turn logins on:

1. Create a free project at [supabase.com](https://supabase.com). Email + password sign-in is enabled by default.
2. `cp .env.example .env` and fill in `SUPABASE_URL` and `SUPABASE_ANON_KEY` (Project Settings → API).
3. Restart the server. It prints `Login: Supabase Auth enabled.`

What changes when it's on:

- The UI shows **Log in / Create account** (Supabase Auth in the browser).
- `/notes`, `/search`, `/notes/load-starter` and `DELETE /notes/{id}` need `Authorization: Bearer <access token>` (401 otherwise).
  The server checks the token with Supabase and caches the result for 60 s.
- Each user sees **their own notes plus the shared sample notes** (N001–N012, and notes saved while login was off),
  search only ranks those notes, and only a note's owner can delete it.
- **`POST /classify` never requires a login** (API contract). Neither do `/health` and `/config`.
- Notes and the search index stay local (SQLite + MiniLM). Supabase is used only to identify the user.

`.env` is git-ignored. The anon key is designed to be public (it is sent to the browser), but never put the
`service_role` key in `.env`. `tests/test_auth.py` checks login enforcement and per-user isolation against a fake
Supabase, so `pytest` needs no account.

## Deployed version (Render)

Live at **https://smart-notes-5sk7.onrender.com**. `render.yaml` deploys the app as one free Render web service (Blueprint: *New → Blueprint* on this repo). Differences
from a local run, on purpose:

- **Search uses TF-IDF, not MiniLM** (`SEARCH_EMBEDDINGS=0`, `requirements-deploy.txt` has no PyTorch): the free plan has
  512 MB of memory, and PyTorch plus the model do not fit. TF-IDF scores 89% hit@3 on the search test set vs 100% for
  MiniLM (RESULTS.md). `GET /health` says which search is running.
- **Notes are not permanent there:** the free plan's disk is wiped on every restart or redeploy, and the service sleeps
  after 15 idle minutes (the first request then takes about a minute). Locally, notes persist in `notes.db`.
- **Logins** are on when `SUPABASE_URL` and `SUPABASE_ANON_KEY` are set in the Render dashboard. `POST /classify`
  never needs a login.

## Using the app

The pages were designed with the [Hallmark](https://github.com/Nutlope/hallmark) design skill (theme: Console) and pass its lint (`sloplint`) with 0 findings at 375, 1280, 1440 and 1920 px.

1. Type a note and press **Save note**. The table shows its ID, predicted category, confidence, and an
   **Uncertain** badge if the model is not confident. An empty note shows an error instead of saving.
2. **Filter** by category. Uncertain notes appear under their best-guess category (still badged); the
   "Uncertain only" filter shows just those.
3. **Search** with a word (`hotel`) or a phrase (`what do I need to buy?`). Results are ranked and show ID, text,
   category and score. If nothing is relevant enough, it says "No good matches" instead of listing unrelated notes.
4. Restart the server: everything is still there.

## Reproduce the evaluation

| Command | What it prints |
| --- | --- |
| `python train.py` | Baselines vs models (CV + validation accuracy/macro-F1), confusion matrix, each mistake with the features that caused it, uncertainty threshold sweep. Saves the model and `reports/`. |
| `python scripts/eval_via_api.py --url http://localhost:8000/classify` | Validation accuracy / macro-F1 and flag rates **through the running API** (must match `train.py`) |
| `python scripts/eval_search.py` | Hit rate @3 (and @1) for keyword, TF-IDF and embedding search on `data/search_queries.json` |
| `python scripts/uncertainty_experiments.py` | Experiments behind the uncertainty design (C values, nearest-neighbour signal, "Other" class) |
| `python examples/test_api.py --url http://localhost:8000/classify` | The provided API format smoke test |
| `pytest` | 31 automated tests (below) |

Headline numbers (details in RESULTS.md):

| | |
| --- | --- |
| Validation accuracy / macro-F1 | keyword baseline 0.660 / 0.654 → **trained model 0.880 / 0.883** |
| Uncertain flag (threshold 0.40) | 5/12 out-of-scope notes flagged, 7/50 validation notes flagged |
| Search hit rate @3 | keyword 56%, TF-IDF 89%, **embeddings 100%** (used in the app) |

## Tests

```bash
pytest
```

- `tests/test_api.py`: `/classify` returns a valid category and boolean `uncertain` for normal notes; an
  out-of-scope note is uncertain; `₹` and ~1,000-character notes work; the same text gets the same answer;
  empty / whitespace / missing / non-string / null / malformed-JSON input returns 4xx and the server keeps working.
- `tests/test_notes.py`: a note survives an app restart with its ID, category and uncertain flag; empty notes are
  rejected; loading starter notes twice adds nothing and user IDs never clash or get reused; filtering works;
  search finds a saved note (including by meaning) and returns nothing for an unrelated query.

Tests use a temporary database, never your `notes.db`.

## How it works

```
note text ──► app/text.py normalize (lowercase, ₹→"rupees", numbers→"num")
          ──► TF-IDF: word 1–2-grams + character 2–5-grams
          ──► logistic regression ──► probabilities for 4 categories
                 category  = highest probability
                 uncertain = highest probability < 0.40
```

- **Model:** chosen by 5-fold cross-validation on `train.csv` only. Character n-grams matter because validation
  notes paraphrase the training notes ("examination" vs "exam").
- **Uncertain:** the model's own confidence, with a threshold chosen to flag as many out-of-scope notes as
  possible while flagging at most 20% of normal notes.
- **Search:** notes and query are embedded with MiniLM; results are ranked by cosine similarity and shown only
  above 0.25.

### Project layout

| Path | Purpose |
| --- | --- |
| `train.py` | Baselines, model selection, evaluation, threshold sweep; saves the model |
| `app/text.py` | Text preprocessing shared by training and serving |
| `app/classifier.py` | Loads the model; returns category, uncertain flag, confidence |
| `app/main.py` | FastAPI server: `/classify`, note routes, search, serves the UI |
| `app/storage.py` | SQLite storage and ID rules |
| `app/search.py` | Keyword, TF-IDF and embedding search, plus the index the app uses |
| `app/load_starter.py` | `python -m app.load_starter` |
| `app/static/landing.html`, `app.html`, `login.html` | The three pages (plain HTML; no build step) |
| `app/static/css/`, `js/`, `img/` | Styles (Hallmark Console theme tokens), page scripts, app screenshots |
| `.hallmark/` | Design log from the Hallmark design skill (theme, decisions) |
| `data/` | Provided datasets + `search_queries.json` (my search test set) |
| `scripts/` | Evaluation scripts listed above |
| `models/classifier.joblib` | Trained model (regenerated by `train.py`) |
| `reports/` | `metrics.json`, `validation_predictions.csv` from `train.py` |

### Other API routes

| Route | Purpose |
| --- | --- |
| `POST /notes` `{"text": ...}` | Classify and save a note (422 if empty) |
| `GET /notes?category=Study` | List notes; `category` is a label, `Uncertain`, or omitted for all |
| `GET /search?q=...` | Ranked matches with scores; empty list + message if nothing is relevant |
| `POST /notes/load-starter` | Same as `python -m app.load_starter` |
| `DELETE /notes/{id}` | Delete a note |
| `GET /health` | Loaded model, threshold and search approach |

## Limitations

- Trained on 156 synthetic notes, so the categories are only as broad as that vocabulary. All 3 distinct
  validation mistakes come from thin vocabulary: "credit card" and "cart" never appear in training, and
  "railway station" appears once, so a time like "10 AM" (common in Study notes) outweighs it.
- Out-of-scope detection is weak: 5 of 12 caught. Notes that *look* like a category slip through, e.g.
  "Doctor's appointment on Tuesday at 4 PM" is called Study with 0.76 confidence.
- 50 validation notes are too few for precise numbers (one note = 2 points of accuracy). The uncertainty threshold
  and search cut-off were tuned on the same data they are reported on.
- Search can return a loosely related note for an unrelated query ("dentist appointment" → "Call grandma this
  weekend", score 0.275), and can miss a literal keyword match ("what do I need to buy?" hides "Buy a new laptop
  stand").
- English only. Logins are optional (Supabase) and identify users only; notes stay in a single local SQLite file.
- Dependencies are pinned to the versions tested on Python 3.15 (scikit-learn 1.10 needs Python ≥ 3.12).
  `torch` makes the install a few hundred MB.

## What I'd do next

See "What I would improve next" in RESULTS.md: more varied training data, a better out-of-scope signal, and a hybrid
keyword + embedding search.

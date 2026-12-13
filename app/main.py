"""FastAPI server: the /classify contract endpoint, note routes, and the web UI.

    uvicorn app.main:app --port 8000      ->  UI at http://localhost:8000/

POST /classify  {"text": "..."} -> {"category": "...", "uncertain": bool, "confidence": float}

Optional Supabase login (app/auth.py): when configured, the note routes need a
logged-in user and only show that user's notes plus shared ones. /classify,
/health, /config and the UI page itself never need a login.
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictStr, field_validator

from app.auth import auth_from_env
from app.classifier import NoteClassifier
from app.search import NoteIndex
from app.storage import DEFAULT_DB, NoteStore

MAX_TEXT_CHARS = 5000  # contract requires accepting up to 1,000; we allow more but not unbounded
STATIC = Path(__file__).resolve().parent / "static"


class TextIn(BaseModel):
    # StrictStr: reject numbers/null/bools instead of silently converting them.
    text: StrictStr

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain at least one non-whitespace character")
        if len(v) > MAX_TEXT_CHARS:
            raise ValueError(f"text must be at most {MAX_TEXT_CHARS} characters")
        return v


class ClassifyResponse(BaseModel):
    category: str
    uncertain: bool
    confidence: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models ONCE at startup, not per request.
    app.state.classifier = NoteClassifier()
    app.state.store = NoteStore(os.environ.get("NOTES_DB", DEFAULT_DB))
    app.state.index = NoteIndex(use_embeddings=os.environ.get("SEARCH_EMBEDDINGS", "1") != "0")
    if app.state.index.fallback_reason:
        print(f"WARNING: embedding search unavailable ({app.state.index.fallback_reason}); using TF-IDF search.")
    app.state.auth = auth_from_env()
    print("Login: Supabase Auth enabled." if app.state.auth else "Login: off (no SUPABASE_URL / SUPABASE_ANON_KEY).")
    yield


app = FastAPI(title="Smart Notes Assistant", lifespan=lifespan)
# Page assets at the site root, so the pages' relative links ("css/...", "js/...")
# resolve the same on disk and from the server.
for _folder in ("css", "js", "img"):
    app.mount(f"/{_folder}", StaticFiles(directory=STATIC / _folder), name=_folder)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Covers malformed JSON, missing field, wrong type and blank text -> 422.
    errors = [{"loc": e.get("loc"), "msg": e.get("msg")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "invalid input", "details": errors})


def current_user_id(request: Request) -> Optional[str]:
    """None when login is off. With login on: the Supabase user id, or 401."""
    auth = request.app.state.auth
    if auth is None:
        return None
    header = request.headers.get("Authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    user = auth.user_for_token(token) if token else None
    if user is None:
        raise HTTPException(401, "Please log in.")
    return user["id"]


# ------------------------------------------------------------- contract endpoint
@app.post("/classify", response_model=ClassifyResponse)
def classify(req: TextIn) -> ClassifyResponse:
    p = app.state.classifier.predict(req.text)
    return ClassifyResponse(category=p.category, uncertain=p.uncertain, confidence=p.confidence)


# ------------------------------------------------------------- notes
@app.post("/notes", status_code=201)
def add_note(req: TextIn, user_id: Optional[str] = Depends(current_user_id)):
    text = req.text.strip()
    return app.state.store.add(text, app.state.classifier.predict(text), user_id=user_id)


@app.get("/notes")
def list_notes(category: Optional[Literal["Study", "Money", "Travel", "Shopping", "Uncertain"]] = None,
               user_id: Optional[str] = Depends(current_user_id)):
    return app.state.store.list(category, user_id=user_id)


@app.delete("/notes/{note_id}")
def delete_note(note_id: str, user_id: Optional[str] = Depends(current_user_id)):
    if not app.state.store.delete(note_id, user_id=user_id):
        raise HTTPException(404, f"note {note_id} not found (or not yours)")
    app.state.index.forget(note_id)
    return {"deleted": note_id}


@app.post("/notes/load-starter")
def load_starter(user_id: Optional[str] = Depends(current_user_id)):
    # Starter notes are shared (no owner), so any logged-in user may load them.
    added = app.state.store.load_starter(app.state.classifier)
    return {"added": added}


@app.get("/search")
def search(q: str, k: int = 5, user_id: Optional[str] = Depends(current_user_id)):
    if not q.strip():
        raise HTTPException(422, "query must not be empty")
    results = app.state.index.search(q, app.state.store.list(user_id=user_id), k=k)
    return {"query": q, "approach": app.state.index.name, "results": results,
            "message": None if results else "No good matches for this search."}


# ------------------------------------------------------------- misc
@app.get("/health")
def health():
    clf = app.state.classifier
    return {"status": "ok", "model": clf.model_name, "threshold": clf.threshold, "search": app.state.index.name}


@app.get("/config")
def config():
    """Tells the UI whether to show the login form. The anon key is public by design."""
    auth = app.state.auth
    if auth is None:
        return {"auth": False}
    return {"auth": True, "supabase_url": auth.url, "supabase_anon_key": auth.anon_key}


# ------------------------------------------------------------- pages (no login needed to load them;
# the notes API decides what a visitor may see)
@app.get("/", include_in_schema=False)
def landing():
    return FileResponse(STATIC / "landing.html")


@app.get("/app", include_in_schema=False)
def app_screen():
    return FileResponse(STATIC / "app.html")


@app.get("/login", include_in_schema=False)
def login_page():
    return FileResponse(STATIC / "login.html")

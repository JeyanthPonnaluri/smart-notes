"""Optional user logins with Supabase Auth.

Login is OFF unless both SUPABASE_URL and SUPABASE_ANON_KEY are set (in the
environment or in a .env file next to the README). With login off the app
behaves exactly as before: no accounts, all notes visible.

With login on, the browser signs in with Supabase (email + password) and sends
its access token as `Authorization: Bearer <token>`. The server asks Supabase
who owns that token (GET /auth/v1/user) and caches the answer for a minute.
POST /classify never requires a login (API contract).
"""
import os
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CACHE_SECONDS = 60


def load_dotenv(path=ROOT / ".env"):
    """Minimal .env reader: KEY=value lines; real environment variables win."""
    if not Path(path).exists():
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class SupabaseAuth:
    def __init__(self, url: str, anon_key: str, client: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self.anon_key = anon_key  # public key, safe to send to the browser
        self._client = client or httpx.Client(timeout=5.0)
        self._cache: dict[str, tuple[dict, float]] = {}
        self._lock = threading.Lock()

    def user_for_token(self, token: str) -> dict | None:
        """Return {"id", "email"} for a valid access token, else None."""
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(token)
            if hit and hit[1] > now:
                return hit[0]
        try:
            r = self._client.get(f"{self.url}/auth/v1/user",
                                 headers={"apikey": self.anon_key, "Authorization": f"Bearer {token}"})
        except httpx.HTTPError:
            return None
        if r.status_code != 200:
            return None
        body = r.json()
        user = {"id": body["id"], "email": body.get("email")}
        with self._lock:
            self._cache[token] = (user, now + CACHE_SECONDS)
        return user


def auth_from_env() -> SupabaseAuth | None:
    load_dotenv()
    url, key = os.environ.get("SUPABASE_URL", ""), os.environ.get("SUPABASE_ANON_KEY", "")
    return SupabaseAuth(url, key) if url and key else None

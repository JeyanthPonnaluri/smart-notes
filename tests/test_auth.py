"""Login mode, with a fake Supabase so tests need no network or account."""
import httpx
import pytest
from fastapi.testclient import TestClient

from app.auth import SupabaseAuth
from app.main import app

TOKENS = {"token-alice": {"id": "uid-alice", "email": "alice@example.com"},
          "token-bob": {"id": "uid-bob", "email": "bob@example.com"}}


def fake_supabase(request: httpx.Request) -> httpx.Response:
    token = request.headers.get("Authorization", "").removeprefix("Bearer ")
    user = TOKENS.get(token)
    return httpx.Response(200, json=user) if user else httpx.Response(401, json={"msg": "invalid JWT"})


@pytest.fixture
def client(db_path):
    with TestClient(app) as c:
        c.app.state.auth = SupabaseAuth("https://fake.supabase.co", "anon-key",
                                        client=httpx.Client(transport=httpx.MockTransport(fake_supabase)))
        yield c


def as_user(token):
    return {"Authorization": f"Bearer {token}"}


def test_note_routes_need_login(client):
    assert client.get("/notes").status_code == 401
    assert client.post("/notes", json={"text": "Buy shoes"}).status_code == 401
    assert client.get("/notes", headers=as_user("forged-token")).status_code == 401
    assert client.get("/search", params={"q": "shoes"}).status_code == 401


def test_classify_and_ui_never_need_login(client):
    assert client.post("/classify", json={"text": "Buy shoes"}).status_code == 200
    assert client.get("/").status_code == 200
    cfg = client.get("/config").json()
    assert cfg["auth"] is True and cfg["supabase_url"] == "https://fake.supabase.co"


def test_users_only_see_their_own_notes_plus_shared(client):
    client.post("/notes/load-starter", headers=as_user("token-alice"))
    alice_note = client.post("/notes", json={"text": "Pay the rent."}, headers=as_user("token-alice")).json()
    bob_note = client.post("/notes", json={"text": "Book a train to Pune."}, headers=as_user("token-bob")).json()

    alice_ids = {n["id"] for n in client.get("/notes", headers=as_user("token-alice")).json()}
    bob_ids = {n["id"] for n in client.get("/notes", headers=as_user("token-bob")).json()}
    assert alice_note["id"] in alice_ids and bob_note["id"] not in alice_ids
    assert bob_note["id"] in bob_ids and alice_note["id"] not in bob_ids
    assert "N001" in alice_ids and "N001" in bob_ids  # starter notes are shared

    # search is scoped too: Alice cannot find Bob's note
    hits = client.get("/search", params={"q": "Pune"}, headers=as_user("token-alice")).json()["results"]
    assert bob_note["id"] not in [h["id"] for h in hits]


def test_only_owner_can_delete(client):
    note = client.post("/notes", json={"text": "Buy a phone case."}, headers=as_user("token-alice")).json()
    assert client.delete(f"/notes/{note['id']}", headers=as_user("token-bob")).status_code == 404
    assert client.delete(f"/notes/{note['id']}", headers=as_user("token-alice")).status_code == 200

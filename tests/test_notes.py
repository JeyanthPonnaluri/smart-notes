from fastapi.testclient import TestClient

from app.main import app


def add(client, text):
    r = client.post("/notes", json={"text": text})
    assert r.status_code == 201, r.text
    return r.json()


def test_note_survives_restart(db_path):
    with TestClient(app) as c:
        saved = add(c, "Call grandma this weekend.")
        assert saved["uncertain"] is True
    with TestClient(app) as c:  # a fresh app start on the same database file
        notes = c.get("/notes").json()
    assert [(n["id"], n["text"], n["category"], n["uncertain"]) for n in notes] == \
           [(saved["id"], saved["text"], saved["category"], True)]


def test_empty_note_rejected(client):
    assert client.post("/notes", json={"text": "   "}).status_code == 422
    assert client.get("/notes").json() == []


def test_starter_load_is_idempotent_and_ids_never_clash(client):
    assert client.post("/notes/load-starter").json() == {"added": 12}
    assert client.post("/notes/load-starter").json() == {"added": 0}
    ids = [n["id"] for n in client.get("/notes").json()]
    assert ids == [f"N{i:03d}" for i in range(1, 13)]

    first = add(client, "Buy a phone case.")["id"]
    client.delete(f"/notes/{first}")
    second = add(client, "Buy a phone charger.")["id"]
    assert first.startswith("U") and second.startswith("U")
    assert second != first  # deleted IDs are never reused


def test_filter_by_category_and_uncertain(client):
    add(client, "Pay the electricity bill by the 28th.")
    add(client, "Call grandma this weekend.")
    money = client.get("/notes?category=Money").json()
    assert any(n["text"].startswith("Pay the electricity") for n in money)
    uncertain = client.get("/notes?category=Uncertain").json()
    assert [n["text"] for n in uncertain] == ["Call grandma this weekend."]
    assert client.get("/notes?category=Food").status_code == 422


def test_search_finds_saved_note(client):
    client.post("/notes/load-starter")
    saved = add(client, "My train to Pune leaves at 6 AM")
    r = client.get("/search", params={"q": "Pune"}).json()
    assert r["results"][0]["id"] == saved["id"]
    # meaning-based match with no shared words: "money transfer" -> N006
    r = client.get("/search", params={"q": "money transfer"}).json()
    assert r["results"][0]["id"] == "N006"


def test_search_says_when_nothing_matches(client):
    client.post("/notes/load-starter")
    r = client.get("/search", params={"q": "gym workout plan"}).json()
    assert r["results"] == [] and r["message"]

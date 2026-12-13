import pytest

LABELS = {"Study", "Money", "Travel", "Shopping"}


@pytest.mark.parametrize("text,expected", [
    ("Revise Python loops before Friday.", "Study"),
    ("Pay my electricity bill tomorrow.", "Money"),
    ("Book a train to Pune.", "Travel"),
    ("Buy a new laptop stand.", "Shopping"),
])
def test_classify_normal_note(client, text, expected):
    r = client.post("/classify", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] in LABELS
    assert isinstance(body["uncertain"], bool)
    assert body["category"] == expected  # clear-cut notes; a regression here means the model broke


def test_out_of_scope_note_is_uncertain(client):
    body = client.post("/classify", json={"text": "Call grandma this weekend."}).json()
    assert body["category"] in LABELS      # still returns a best guess
    assert body["uncertain"] is True


def test_non_ascii_and_long_note(client):
    assert client.post("/classify", json={"text": "Move ₹2,000 into savings."}).status_code == 200
    assert client.post("/classify", json={"text": "Pay the rent. " * 71}).status_code == 200  # ~1,000 chars


def test_same_text_same_response(client):
    a = client.post("/classify", json={"text": "Return the defective headphones."}).json()
    b = client.post("/classify", json={"text": "Return the defective headphones."}).json()
    assert a == b


@pytest.mark.parametrize("body", [
    b'{"text": ""}',
    b'{"text": "   \\n\\t "}',
    b'{"note": "Pay rent"}',
    b'{"text": 42}',
    b'{"text": null}',
    b'{"text": ["a"]}',
    b'[1, 2]',
    b'{"text": ',
])
def test_invalid_input_returns_4xx(client, body):
    r = client.post("/classify", content=body, headers={"Content-Type": "application/json"})
    assert 400 <= r.status_code < 500
    # and the server keeps working afterwards
    assert client.post("/classify", json={"text": "Buy shoes"}).status_code == 200

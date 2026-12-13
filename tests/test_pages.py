"""The three pages and their assets are served, and every asset they link exists."""
import re

import pytest

PAGES = {"/": "Notes that file themselves.", "/app": "New note", "/login": "Create account"}


@pytest.mark.parametrize("path,text", PAGES.items())
def test_page_loads(client, path, text):
    r = client.get(path)
    assert r.status_code == 200 and text in r.text


@pytest.mark.parametrize("path", PAGES)
def test_every_linked_asset_exists(client, path):
    html = client.get(path).text
    refs = re.findall(r'(?:href|src|srcset)="((?:css|js|img)/[^"]+)"', html)
    assert refs, "page links no local assets"
    for ref in refs:
        assert client.get("/" + ref).status_code == 200, ref

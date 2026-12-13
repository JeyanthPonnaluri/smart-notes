"""Re-run the validation metrics through the live POST /classify endpoint.

    python scripts/eval_via_api.py --url http://localhost:8000/classify

This is what the reviewers do; the numbers must match `python train.py`.
"""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen

from sklearn.metrics import accuracy_score, f1_score

DATA = Path(__file__).resolve().parent.parent / "data"


def classify(url, text):
    req = Request(url, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=4) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/classify")
    url = ap.parse_args().url

    val = list(csv.DictReader(open(DATA / "validation.csv", encoding="utf-8")))
    oos = list(csv.DictReader(open(DATA / "out_of_scope_examples.csv", encoding="utf-8")))
    val_out = [classify(url, r["text"]) for r in val]
    oos_out = [classify(url, r["text"]) for r in oos]

    y, pred = [r["category"] for r in val], [o["category"] for o in val_out]
    print(f"Validation via API: n={len(val)} accuracy={accuracy_score(y, pred):.3f} "
          f"macro-F1={f1_score(y, pred, average='macro'):.3f}")
    print(f"Uncertain flag: validation flagged {sum(o['uncertain'] for o in val_out)}/{len(val)}, "
          f"out-of-scope flagged {sum(o['uncertain'] for o in oos_out)}/{len(oos)}")


if __name__ == "__main__":
    main()

"""Evaluate search approaches on data/search_queries.json over the 12 starter notes.

    python scripts/eval_search.py

Reports hit rate @3 (share of queries with an expected note in the top 3) and,
for queries that should find nothing, whether each approach correctly returns
no result above its relevance cut-off.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.search import EmbeddingSearch, KeywordSearch, TfidfSearch, content_words  # noqa: E402

K = 3


def main():
    notes = json.loads((ROOT / "data" / "starter_notes.json").read_text(encoding="utf-8"))
    queries = json.loads((ROOT / "data" / "search_queries.json").read_text(encoding="utf-8"))
    text_of = {n["id"]: n["text"] for n in notes}
    answerable = [q for q in queries if q["expected"]]
    unanswerable = [q for q in queries if not q["expected"]]

    # Verify (not just claim) which queries share no content word with their targets.
    no_overlap = {q["query"] for q in answerable
                  if all(not (content_words(q["query"]) & content_words(text_of[e])) for e in q["expected"])}
    print(f"{len(queries)} queries: {len(answerable)} with expected notes "
          f"({len(no_overlap)} share no content words with their target), {len(unanswerable)} with no answer\n")

    searchers = [KeywordSearch(), TfidfSearch(), EmbeddingSearch()]
    summary, failures = [], {}
    for s in searchers:
        s.fit(notes)
        hits, hits1, hits_cut, hits_no, fails = 0, 0, 0, 0, []
        for q in answerable:
            ranked = s.search(q["query"])
            top = [i for i, score in ranked[:K] if score > 0]
            shown = [i for i, score in ranked[:K] if score >= s.min_score]  # what the app displays
            hit = any(e in top for e in q["expected"])
            hits += hit
            hits1 += bool(top) and top[0] in q["expected"]
            hits_cut += any(e in shown for e in q["expected"])
            hits_no += hit and q["query"] in no_overlap
            if not hit:
                fails.append((q["query"], q["expected"], top))
        empty_ok = sum(all(score < s.min_score for _, score in s.search(q["query"])) for q in unanswerable)
        n = len(answerable)
        summary.append((s.name, hits / n, hits1 / n, hits_cut / n, hits_no, empty_ok))
        failures[s.name] = fails

    print(f"{'Approach':38} {'hit@3':>6} {'hit@1':>6} {'hit@3 after cut-off':>20} "
          f"{'no-overlap hit@3':>17} {'no-answer -> empty':>19}")
    for name, rate, rate1, rate_cut, hits_no, empty_ok in summary:
        print(f"{name:38} {rate:6.0%} {rate1:6.0%} {rate_cut:20.0%} "
              f"{hits_no:>11}/{len(no_overlap):<5} {empty_ok:>13}/{len(unanswerable)}")
    print(f"\nNo-overlap queries (verified): {sorted(no_overlap)}")

    for name, fails in failures.items():
        print(f"\nFailed queries - {name}:")
        for query, exp, top in fails or [("(none)", [], [])]:
            print(f"  {query!r:36} expected {exp} got top-3 {top}")

    print("\nTop results per query for the embedding approach (score):")
    emb = searchers[-1]
    for q in queries:
        top = emb.search(q["query"])[:K]
        print(f"  {q['query']!r:36} " + ", ".join(f"{i}:{sc:.2f}" for i, sc in top)
              + ("   <- no answer expected" if not q["expected"] else ""))


if __name__ == "__main__":
    main()

"""Load data/starter_notes.json (IDs N001-N012). Safe to run more than once.

    python -m app.load_starter
"""
from app.classifier import NoteClassifier
from app.storage import NoteStore


def main():
    store = NoteStore()
    added = store.load_starter(NoteClassifier())
    print(f"Added {added} new starter notes (notes already present are skipped). Database: {store.db_path}")


if __name__ == "__main__":
    main()

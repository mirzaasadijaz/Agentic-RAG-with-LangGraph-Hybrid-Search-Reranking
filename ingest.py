"""
Build the local hybrid-search index from DATA_DIR. Run this once (and again
any time the source documents change) before using the app. Safe to re-run:
each run fully rebuilds the index rather than adding to it.

API keys are optional here: the grading LLM is only used to write a short
description of the documents for the router, and raw excerpts are used if
the key is missing.

Usage:
    python ingest.py
"""
import sys

from src import config
from src.retrieval import build_vectorstore, load_and_split_documents


def main():
    config.validate_config()
    print(f"Loading documents from {config.DATA_DIR} ...")
    chunks = load_and_split_documents(config.DATA_DIR)
    sources = sorted({c.metadata["source"] for c in chunks})
    print(f"Split {len(sources)} file(s) into {len(chunks)} chunks "
          f"(size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}).")

    print(f"Rebuilding Chroma index at {config.CHROMA_DIR} "
          f"(model={config.EMBEDDING_MODEL}, first run downloads the model) ...")
    build_vectorstore(chunks, persist_directory=config.CHROMA_DIR)

    print("Done. The BM25 (sparse) index needs no separate build step - it's "
          "rebuilt in memory from DATA_DIR each time the app starts.")
    print("\nYou can now run:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())

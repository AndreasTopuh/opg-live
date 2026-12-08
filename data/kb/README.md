# data/kb/ - knowledge base of Stage 3 (38 entries, 21 sources)

Hand-written entries, embedded with BGE-M3 and searched with NumPy cosine similarity (no FAISS).

- `chunks.jsonl` - the 38 entries: `id`, `class`, `text`, `source` (label shown to the model), `source_loc`
  (page, section or "abstract" where the statement was checked).
- `kb_meta.json`, `kb_embeddings.npy` - written by `scripts/stage3/embed_kb.py` (git-ignored).

Every entry was checked against the cited source (8 December 2026). Used by the thesis
experiment (`scripts/stage3/final_run.py`) and the demo.

Rebuild the embeddings after any change:

    python scripts/stage3/embed_kb.py --chunks data/kb/chunks.jsonl

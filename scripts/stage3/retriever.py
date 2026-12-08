"""
RAG retriever: cosine similarity (NumPy) top-k chunks for a query.
KB is small (~28) -> brute-force cosine is already optimal, no FAISS needed.
"""
import json
import os

import numpy as np


def aspect_queries(disease):
    """The three retrieval aspects used in the thesis experiment (run_stage3.py)
    and in the demo backend. One definition so the two cannot drift apart."""
    return [
        f"{disease} on a panoramic dental radiograph: radiographic appearance",
        f"{disease}: clinical management and treatment",
        f"{disease}: differential diagnosis and normal structures that mimic it",
    ]


TOOTH = {"1": "incisor", "2": "incisor", "3": "canine", "4": "premolar", "5": "premolar",
         "6": "molar", "7": "molar", "8": "third molar"}


def tooth_queries(disease, fdi):
    """The three aspects of aspect_queries(), naming the tooth as well. Used by the final
    experiment (final_run.py), so that an upper third molar is not answered with entries on
    the mandibular canal. Without a tooth number it falls back to aspect_queries()."""
    if not fdi:
        return aspect_queries(disease)
    where = f"{disease}, {'upper' if fdi[0] in '12' else 'lower'} {TOOTH[fdi[1]]}"
    return [
        f"{where}, on a panoramic dental radiograph: radiographic appearance",
        f"{where}: clinical management and treatment",
        f"{where}: differential diagnosis and normal structures that mimic it",
    ]


class Retriever:
    def __init__(self, kb_dir):
        self.emb = np.load(f"{kb_dir}/kb_embeddings.npy")          # N x d (already normalized)
        self.chunks = json.load(open(f"{kb_dir}/kb_meta.json", encoding="utf-8"))
        self._model = None

    def _encode(self, text):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer("BAAI/bge-m3")
        q = self._model.encode([text], normalize_embeddings=True)
        return np.asarray(q, dtype=np.float32)[0]

    def search(self, query, k=4, disease=None, reserve_other=1, always=()):
        """Top-k chunks for `query` (a string, or a list of aspect queries).

        With a single fixed per-class query the June pilot retrieved the same 4
        same-class chunks every time and 14 of 27 chunks were never returned at
        all -- retrieval was a class lookup, not retrieval. Two changes fix that:

        * `query` may be a list (e.g. radiographic appearance / management /
          differential). Chunks are scored by their BEST similarity over the
          aspects, so a management or differential chunk can win a slot without
          having to beat appearance chunks on their own terms.
        * `reserve_other` slots are held for chunks whose class is NOT `disease`
          -- the general, mimic and scope entries. Without a reservation those
          never outrank same-class text, so the model is never offered anything
          it could contradict, and a hallucination metric has nothing to bite on.

        * `always` lists ids that take a slot whatever their rank. The final
          experiment uses it for the definition of the proposed condition.

        Retrieval stays deterministic and is done once per detection, so all
        three arms still receive an identical knowledge base.
        """
        queries = [query] if isinstance(query, str) else list(query)
        sims = np.max(np.stack([self.emb @ self._encode(t) for t in queries]), axis=0)
        order = list(np.argsort(-sims))

        def take(idxs, n):
            out = []
            for i in idxs:
                c = dict(self.chunks[i])
                c["score"] = float(sims[i])
                out.append(c)
                if len(out) >= n:
                    break
            return out

        if disease is None or reserve_other <= 0:
            return take(order, k)

        same = [i for i in order if self.chunks[i].get("class") == disease]
        other = [i for i in order if self.chunks[i].get("class") != disease]
        n_other = min(reserve_other, k)
        if always:
            same = ([i for i in same if self.chunks[i]["id"] in always]
                    + [i for i in same if self.chunks[i]["id"] not in always])
        picked = take(same, k - n_other) + take(other, n_other)
        picked.sort(key=lambda c: -c["score"])
        return picked[:k]


if __name__ == "__main__":
    import sys

    kb = sys.argv[1] if len(sys.argv) > 1 else "/content/opg-live/data/kb"
    r = Retriever(kb)
    for c in r.search("radiolucency at the root apex non-vital tooth", k=3):
        print(round(c["score"], 3), c["id"], "-", c["text"][:70])

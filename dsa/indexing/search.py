"""Semantic and hybrid search over indexed frames.

* **Semantic** - TF-IDF vectors (word 1-2 grams + character 3-5 grams, so
  "F150" still matches "F-150" and typos are tolerated) with cosine
  similarity. Runs offline in milliseconds for tens of thousands of frames.
  The index is rebuilt lazily only when new frames were written.
* **Hybrid** - Reciprocal Rank Fusion (RRF) of the semantic ranking and the
  FTS5/BM25 keyword ranking. RRF needs no score calibration between the two
  retrievers and is the standard way to combine them.

Swapping TF-IDF for neural sentence embeddings (e.g. sentence-transformers
or CLIP text embeddings) only requires replacing `_SemanticIndex.build`.
"""

from __future__ import annotations

from typing import Optional

from ..perception.lexicon import ACTIONS, SEARCH_SYNONYMS
from .store import FrameIndex

RRF_K = 60


class _SemanticIndex:
    def __init__(self, version: int, ids: list[int], vectorizer, matrix):
        self.version, self.ids, self.vectorizer, self.matrix = version, ids, vectorizer, matrix

    @classmethod
    def build(cls, index: FrameIndex) -> Optional[_SemanticIndex]:
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer

        docs = index.all_frames_text()
        if not docs:
            return None
        ids = [d[0] for d in docs]
        texts = [d[1].lower() for d in docs]
        word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        matrix = hstack([word.fit_transform(texts), char.fit_transform(texts) * 0.5]).tocsr()
        return cls(index.version, ids, (word, char), matrix)

    def query(self, text: str, limit: int) -> list[tuple[int, float]]:
        from scipy.sparse import hstack
        from sklearn.preprocessing import normalize

        word, char = self.vectorizer
        q = expand_query(text.lower())
        vec = hstack([word.transform([q]), char.transform([q]) * 0.5]).tocsr()
        sims = (normalize(self.matrix) @ normalize(vec).T).toarray().ravel()
        order = sims.argsort()[::-1][:limit]
        return [(self.ids[i], float(sims[i])) for i in order if sims[i] > 0.05]


def expand_query(text: str) -> str:
    """Add synonyms (truck -> pickup, jumping -> climbing) and sibling verb forms (scaling -> climbing)."""
    words = text.split()
    extra: list[str] = []
    for w in words:
        extra.extend(SEARCH_SYNONYMS.get(w, SEARCH_SYNONYMS.get(w.rstrip("s"), [])))
        if w in ACTIONS:
            extra.extend([s for s, canon in ACTIONS.items() if canon == ACTIONS[w] and s != w][:4])
    return " ".join(words + extra)


def semantic_search(index: FrameIndex, text: str, limit: int = 10) -> list[dict]:
    sem = index._semantic
    if sem is None or sem.version != index.version:
        sem = _SemanticIndex.build(index)
        index._semantic = sem
    if sem is None:
        return []
    hits = sem.query(text, limit)
    frames = index.get_frames([fid for fid, _ in hits])
    score = dict(hits)
    for f in frames:
        f["score"] = round(score[f["frame_id"]], 4)
    return frames


def hybrid_search(index: FrameIndex, text: str, limit: int = 10) -> list[dict]:
    """Reciprocal Rank Fusion of BM25 keyword search and TF-IDF semantic search."""
    keyword = index.search_text(text, limit=limit * 3, mode="or")
    semantic = semantic_search(index, text, limit=limit * 3)
    fused: dict[int, float] = {}
    for ranking in (keyword, semantic):
        for rank, f in enumerate(ranking):
            fused[f["frame_id"]] = fused.get(f["frame_id"], 0.0) + 1.0 / (RRF_K + rank + 1)
    best = sorted(fused, key=lambda fid: -fused[fid])[:limit]
    frames = index.get_frames(best)
    for f in frames:
        f["score"] = round(fused[f["frame_id"]], 5)
    return frames

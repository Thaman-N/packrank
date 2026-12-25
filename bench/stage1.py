from pathlib import Path
import faiss
import numpy as np


class FaissRetriever:
    def __init__(self, corpus_vecs: np.ndarray) -> None:
        vecs = np.ascontiguousarray(corpus_vecs, dtype=np.float32)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    @classmethod
    def from_dir(cls, data_dir: Path) -> "FaissRetriever":
        return cls(np.load(data_dir / "stage1_corpus.npy"))

    def search(self, query_vecs: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(query_vecs, dtype=np.float32)
        scores, doc_indices = self.index.search(q, top_k)
        return scores, doc_indices
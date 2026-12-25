import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ranx import Qrels, Run, evaluate
from safetensors.torch import load_file

from bench.stage1 import FaissRetriever
# from packrank.index import Int4MaxSimIndex


def fp16_maxsim_rerank(
    q_vecs: torch.Tensor,
    cand_indices: np.ndarray,
    c_emb: torch.Tensor,
    c_idx: torch.Tensor,
) -> list[float]:
    """Unquantized FP16 upper-bound baseline for nDCG@10 comparison."""
    scores = []
    q_f32 = q_vecs.float()
    for doc_idx in cand_indices:
        offset, count = int(c_idx[doc_idx, 0]), int(c_idx[doc_idx, 1])
        if count == 0:
            scores.append(0.0)
            continue
        d_f32 = c_emb[offset : offset + count].float()
        sim = q_f32 @ d_f32.T  # [Q, D]
        scores.append(float(sim.max(dim=-1).values.sum().item()))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--stage2", default="fp16", choices=["none", "fp16", "native", "int4", "debug"])
    parser.add_argument("--packed-index", default=None, help="Path to packed INT4 .safetensors file")
    args = parser.parse_args()

    base = Path(args.data_dir) / args.dataset
    with open(base / "meta.json") as f:
        meta = json.load(f)

    doc_ids: list[str] = meta["doc_ids"]
    query_ids: list[str] = meta["query_ids"]
    qrels = Qrels(meta["qrels"])

    retriever = FaissRetriever.from_dir(base)
    s1_queries = np.load(base / "stage1_queries.npy")
    s1_scores, s1_indices = retriever.search(s1_queries, args.top_k)

    if args.stage2 == "debug":
        from packrank.index import Int4MaxSimIndex

        query_path = base / "colbert_queries.safetensors"
        q_data = load_file(str(query_path), device="cuda")
        index = Int4MaxSimIndex.from_fp16_debug(base / "colbert_corpus.safetensors")
        off, cnt = (int(x) for x in q_data["index"][0])
        print(f"[disk -> GPU] {query_path}", flush=True)
        print(f"[Python] inspect only qid={query_ids[0]}: query token offset={off}, count={cnt}", flush=True)
        q_vecs = q_data["embeddings"][off:off + cnt]
        cand_tensor = torch.tensor(s1_indices[0], dtype=torch.int32, device="cuda")
        print(f"[FAISS CPU -> GPU] first candidate document IDs: {s1_indices[0, :8].tolist()}", flush=True)
        scores = index.score_candidates(q_vecs, cand_tensor)
        preview = scores[:8].cpu().tolist()
        print(f"[GPU -> CPU] dummy scores on CPU: {preview} (first {len(preview)} of {scores.numel()})", flush=True)
        print("Debug complete: zeros are placeholders; retrieval quality was not evaluated.", flush=True)
        return

    run_dict: dict[str, dict[str, float]] = {}

    if args.stage2 == "none":
        for q_i, qid in enumerate(query_ids):
            run_dict[qid] = {doc_ids[d_i]: float(sc) for d_i, sc in zip(s1_indices[q_i], s1_scores[q_i])}

    elif args.stage2 == "fp16":
        q_data = load_file(str(base / "colbert_queries.safetensors"), device="cuda")
        c_data = load_file(str(base / "colbert_corpus.safetensors"), device="cuda")
        for q_i, qid in enumerate(query_ids):
            off, cnt = int(q_data["index"][q_i, 0]), int(q_data["index"][q_i, 1])
            q_vecs = q_data["embeddings"][off : off + cnt]
            reranked = fp16_maxsim_rerank(q_vecs, s1_indices[q_i], c_data["embeddings"], c_data["index"])
            run_dict[qid] = {doc_ids[d_i]: sc for d_i, sc in zip(s1_indices[q_i], reranked)}

    elif args.stage2 in ("native", "int4"):
        from packrank.index import Int4MaxSimIndex
        if args.stage2 == "int4":
            if not args.packed_index:
                raise ValueError("--packed-index is required when --stage2 int4")
            index = Int4MaxSimIndex.from_packed(args.packed_index, device="cuda")
        else:
            index = Int4MaxSimIndex.from_fp16(base / "colbert_corpus.safetensors", device="cuda")
        q_data = load_file(str(base / "colbert_queries.safetensors"), device="cuda")
        for q_i, qid in enumerate(query_ids):
            off, cnt = int(q_data["index"][q_i, 0]), int(q_data["index"][q_i, 1])
            q_vecs = q_data["embeddings"][off : off + cnt]
            cand_tensor = torch.tensor(s1_indices[q_i], dtype=torch.int32, device="cuda")
            reranked = index.score_candidates(q_vecs, cand_tensor).cpu().tolist()
            run_dict[qid] = {doc_ids[d_i]: float(sc) for d_i, sc in zip(s1_indices[q_i], reranked)}

    ndcg = evaluate(qrels, Run(run_dict), "ndcg@10")
    print(f"Dataset: {args.dataset} | Stage-2: {args.stage2} | Top-K: {args.top_k} | nDCG@10: {ndcg:.4f}")


if __name__ == "__main__":
    main()
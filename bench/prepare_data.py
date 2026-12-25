import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from pylate import models as pylate_models
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer


@torch.inference_mode()
def encode_dense(texts: list[str], model_name: str, device: str, batch_size: int = 64) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        out = model(**batch).last_hidden_state[:, 0]  # CLS pooling for BGE
        chunks.append(F.normalize(out, p=2, dim=-1).cpu().numpy().astype(np.float32))
    return np.vstack(chunks)


@torch.inference_mode()
def encode_colbert(
    texts: list[str],
    is_query: bool,
    device: str,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    model = pylate_models.ColBERT(
        model_name_or_path="lightonai/GTE-ModernColBERT-v1",
        device=device,
    )
    # Returns a list of numpy arrays, each shaped [num_tokens, 128]
    embs = model.encode(texts, batch_size=batch_size, is_query=is_query, show_progress_bar=True)

    all_vecs: list[torch.Tensor] = []
    offsets_counts: list[tuple[int, int]] = []
    cursor = 0
    for arr in embs:
        t = torch.from_numpy(arr).half()
        count = int(t.shape[0])
        all_vecs.append(t)
        offsets_counts.append((cursor, count))
        cursor += count

    flat_embeddings = torch.cat(all_vecs, dim=0).contiguous()
    index_table = torch.tensor(offsets_counts, dtype=torch.int64)
    return flat_embeddings, index_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="scifact", choices=["scifact", "fiqa"])
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out = Path(args.out_dir) / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    corpus_ds = load_dataset(f"BeIR/{args.dataset}", "corpus")["corpus"]
    queries_ds = load_dataset(f"BeIR/{args.dataset}", "queries")["queries"]
    qrels_ds = load_dataset(f"BeIR/{args.dataset}-qrels", split="test")

    doc_ids = [str(r["_id"]) for r in corpus_ds]
    doc_texts = [f"{r.get('title', '')} {r['text']}".strip() for r in corpus_ds]

    # Filter to queries that actually have test qrels
    qrels: dict[str, dict[str, int]] = {}
    for row in qrels_ds:
        qid, did, score = str(row["query-id"]), str(row["corpus-id"]), int(row["score"])
        if score > 0:
            qrels.setdefault(qid, {})[did] = score

    query_ids = [str(r["_id"]) for r in queries_ds if str(r["_id"]) in qrels]
    query_texts = [r["text"] for r in queries_ds if str(r["_id"]) in qrels]

    print(f"[{args.dataset}] Encoding Stage-1 dense vectors ({len(doc_ids)} docs, {len(query_ids)} queries)...")
    np.save(out / "stage1_corpus.npy", encode_dense(doc_texts, "BAAI/bge-small-en-v1.5", args.device))
    np.save(out / "stage1_queries.npy", encode_dense(query_texts, "BAAI/bge-small-en-v1.5", args.device))

    print(f"[{args.dataset}] Encoding 128-dim ColBERTv2 FP16 token embeddings...")
    c_emb, c_idx = encode_colbert(doc_texts, is_query=False, device=args.device)
    q_emb, q_idx = encode_colbert(query_texts, is_query=True, device=args.device)

    save_file({"embeddings": c_emb, "index": c_idx}, str(out / "colbert_corpus.safetensors"))
    save_file({"embeddings": q_emb, "index": q_idx}, str(out / "colbert_queries.safetensors"))

    with open(out / "meta.json", "w") as f:
        json.dump({"doc_ids": doc_ids, "query_ids": query_ids, "qrels": qrels}, f)

    print(f"Saved artifacts to {out} ({c_emb.shape[0]:,} total corpus tokens).")


if __name__ == "__main__":
    main()
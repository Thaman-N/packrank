"""Native FP16 versus fused INT4 memory; run each method in a fresh process."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from bench.stage1 import FaissRetriever
from packrank.index import Int4MaxSimIndex


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/scifact'))
    parser.add_argument('--packed-index', type=Path)
    parser.add_argument('--method', choices=['native', 'int4'], required=True)
    parser.add_argument('--top-k', type=int, default=512)
    parser.add_argument('--queries', type=int, default=16)
    parser.add_argument('--corpus-copies', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.data_dir / 'meta.json').read_text())
    if (not 1 <= args.top_k <= len(meta['doc_ids']) or args.queries < 1 or args.corpus_copies < 1
            or not meta['query_ids']):
        parser.error('Require positive queries/corpus-copies and top-k within the base corpus')
    if args.method == 'int4' and args.packed_index is None:
        parser.error('--packed-index is required for int4')
    index = (Int4MaxSimIndex.from_packed(args.packed_index) if args.method == 'int4'
             else Int4MaxSimIndex.from_fp16(args.data_dir / 'colbert_corpus.safetensors'))
    fields = ['_packed', '_scales'] if args.method == 'int4' else ['_embeddings']
    tokens = len(getattr(index, fields[0]))
    documents = len(index._index)
    base_bytes = sum(getattr(index, f).numel() * getattr(index, f).element_size() for f in fields)
    free, _ = torch.cuda.mem_get_info()
    if args.corpus_copies * (base_bytes + index._index.numel() * 8) > free - 2 * 2**30:
        parser.error('Requested corpus replication exceeds safe free VRAM budget')
    queries = load_file(str(args.data_dir / 'colbert_queries.safetensors'))
    q_gpu = queries['embeddings'].cuda()
    selected = np.sort(np.random.default_rng(42).choice(len(meta['query_ids']),
                                                       min(args.queries, len(meta['query_ids'])), replace=False))
    _, ids = FaissRetriever.from_dir(args.data_dir).search(
        np.load(args.data_dir / 'stage1_queries.npy')[selected], args.top_k)

    def workload(candidate_ids):
        scores = []
        for qi, candidates in zip(selected, candidate_ids):
            off, count = queries['index'][qi].tolist()
            scores.append(index.score_candidates(q_gpu[off:off + count], candidates).cpu().tolist())
        return scores

    gpu_ids = torch.tensor(ids, dtype=torch.int32, device='cuda')
    original_scores = workload(gpu_ids)
    del gpu_ids
    if args.corpus_copies > 1:
        table = index._index.cpu().repeat(args.corpus_copies, 1)
        table[:, 0] += torch.arange(args.corpus_copies).repeat_interleave(documents) * tokens
        for field in fields:
            data = getattr(index, field)
            repeats = (args.corpus_copies,) + (1,) * (data.ndim - 1)
            setattr(index, field, data.repeat(*repeats))
            del data
        index._index = table.cuda()
        if args.method == 'native':
            index._ranges = table
        ids = ids + (np.arange(ids.size).reshape(ids.shape) % args.corpus_copies) * documents
    gpu_ids = torch.tensor(ids, dtype=torch.int32, device='cuda')
    workload(gpu_ids)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        scores = workload(gpu_ids)
        torch.cuda.synchronize()
        assert np.isfinite(scores).all()
    assert torch.cuda.memory_allocated() == resident, 'Scoring retained CUDA allocations'
    np.testing.assert_allclose(scores, original_scores, rtol=2e-4, atol=2e-4)
    report = {
        'method': args.method, 'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
        'corpus_copies': args.corpus_copies, 'tokens': tokens * args.corpus_copies,
        'queries': len(selected), 'top_k': args.top_k, 'measured_passes': 3,
        'embedding_bytes': sum(getattr(index, f).numel() * getattr(index, f).element_size() for f in fields),
        'index_bytes': index._index.numel() * index._index.element_size(),
        'resident_allocated_bytes': resident,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'extra_peak_bytes': torch.cuda.max_memory_allocated() - resident,
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'repeat_score_max_abs_difference': float(np.max(np.abs(np.asarray(scores) - np.asarray(original_scores)))),
        'scope': 'resident corpus plus per-request preparation/scoring; native includes padding, INT4 stays packed',
        'timing': 'not measured',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

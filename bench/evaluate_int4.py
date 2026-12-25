"""Paired retrieval evaluation on identical candidates; no downloads or encoding."""
import argparse
import json
from pathlib import Path

import numpy as np
from ranx import Qrels, Run, evaluate
from safetensors.torch import load_file
import torch

from bench.eval_beir import fp16_maxsim_rerank
from bench.stage1 import FaissRetriever
from packrank.index import Int4MaxSimIndex
from packrank.reference import unpack_int4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/scifact'))
    parser.add_argument('--packed-index', type=Path, required=True)
    parser.add_argument('--top-k', type=int, nargs='+', default=[32, 100, 512])
    parser.add_argument('--output', type=Path, default=Path('bench/results/int4-evaluation.json'))
    args = parser.parse_args()
    meta = json.loads((args.data_dir / 'meta.json').read_text())
    if not args.top_k or min(args.top_k) < 1 or max(args.top_k) > len(meta['doc_ids']):
        parser.error('top-k must be between 1 and the number of documents')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    qrels = Qrels(meta['qrels'])
    retriever = FaissRetriever.from_dir(args.data_dir)
    _, candidates = retriever.search(np.load(args.data_dir / 'stage1_queries.npy'), max(args.top_k))
    queries = load_file(str(args.data_dir / 'colbert_queries.safetensors'), device='cuda')
    native = Int4MaxSimIndex.from_fp16(args.data_dir / 'colbert_corpus.safetensors')
    packed = Int4MaxSimIndex.from_packed(args.packed_index)
    # Oracle only: intentionally materializes the complete dequantized FP32 corpus.
    decoded = unpack_int4(packed._packed, packed._scales)
    report = {
        'dataset_directory': str(args.data_dir), 'queries': len(meta['query_ids']),
        'documents': len(meta['doc_ids']), 'tokens': len(native._embeddings),
        'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
        'storage': {
            'fp16_embedding_bytes': native._embeddings.numel() * 2,
            'int4_embedding_bytes': packed._packed.numel() + packed._scales.numel() * 2,
            'document_index_bytes': packed._index.numel() * 8,
            'fp16_file_bytes': (args.data_dir / 'colbert_corpus.safetensors').stat().st_size,
            'int4_file_bytes': args.packed_index.stat().st_size,
        }, 'results': [], 'paired_comparisons': [],
    }
    for k in args.top_k:
        scores_by_method = {}
        per_query = {}
        for method in ('stage1', 'fp32', 'native', 'int4', 'quantized_reference'):
            scores = []
            run = {}
            for i, qid in enumerate(meta['query_ids']):
                off, count = queries['index'][i].tolist()
                q = queries['embeddings'][off:off + count]
                ids = candidates[i, :k]
                if method == 'stage1':
                    sc = (-np.arange(k)).astype(float).tolist()
                elif method in ('fp32', 'quantized_reference'):
                    documents = native._embeddings if method == 'fp32' else decoded
                    sc = fp16_maxsim_rerank(q, ids, documents, native._index)
                else:
                    index = native if method == 'native' else packed
                    sc = index.score_candidates(q, torch.tensor(ids, dtype=torch.int32, device='cuda')).cpu().tolist()
                assert np.isfinite(sc).all()
                scores.append(sc)
                run[qid] = {meta['doc_ids'][int(d)]: float(s) for d, s in zip(ids, sc)}
            scores_by_method[method] = np.asarray(scores)
            ranking = Run(run)
            metrics = evaluate(qrels, ranking, ['ndcg@10', 'recall@100'], return_mean=False)
            ndcg = np.asarray(metrics['ndcg@10'])
            per_query[method] = ndcg
            row = {'top_k': k, 'method': method,
                   'ndcg@10': float(ndcg.mean()), 'recall@100': float(np.mean(metrics['recall@100'])),
                   'query_ndcg@10': dict(zip(ranking.get_query_ids(), ndcg.tolist()))}
            report['results'].append(row)
            print(f"K={k} {method}: nDCG@10={row['ndcg@10']:.8f}, recall@100={row['recall@100']:.8f}", flush=True)
        np.testing.assert_allclose(scores_by_method['int4'], scores_by_method['quantized_reference'],
                                   rtol=2e-4, atol=2e-4)
        delta = per_query['int4'] - per_query['fp32']
        bootstrap = np.random.default_rng(42).choice(delta, size=(5000, len(delta))).mean(axis=1)
        report['paired_comparisons'].append({
            'top_k': k, 'ndcg_delta_int4_minus_fp32': float(delta.mean()),
            'relative_ndcg_change_percent': (float(100 * delta.mean() / per_query['fp32'].mean())
                                             if per_query['fp32'].mean() != 0 else None),
            'improved_queries': int((delta > 1e-12).sum()),
            'worse_queries': int((delta < -1e-12).sum()),
            'unchanged_queries': int((np.abs(delta) <= 1e-12).sum()),
            'bootstrap_95pct_delta_interval': np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            'max_abs_score_error_vs_quantized_reference': float(np.max(np.abs(
                scores_by_method['int4'] - scores_by_method['quantized_reference']))),
            'quantized_reference_ndcg': float(per_query['quantized_reference'].mean()),
        })
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Saved paired quality results to {args.output}', flush=True)


if __name__ == '__main__':
    main()

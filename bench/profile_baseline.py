"""FP32 MaxSim baselines only; no quantization or custom kernels.

Run: python -m bench.profile_baseline --queries 16 --repeats 3
Timings include candidate preparation, scoring, synchronization and Python results.
"""
import argparse
import gc
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import torch
from ranx import Qrels, Run, evaluate
from safetensors.torch import load_file

from bench.eval_beir import fp16_maxsim_rerank
from bench.stage1 import FaissRetriever


def padded_maxsim(q: torch.Tensor, docs: list[torch.Tensor]) -> list[float]:
    if not docs:
        return []
    lengths = [len(d) for d in docs]
    longest = max(lengths)
    if longest == 0:
        return [0.0] * len(docs)
    padded = torch.zeros((len(docs), longest, q.shape[1]), dtype=q.dtype, device=q.device)
    for i, doc in enumerate(docs):
        padded[i, :len(doc)] = doc
    d_f32 = padded.float()
    q_f32 = q.float()
    sim = torch.matmul(q_f32, d_f32.transpose(1, 2))
    counts = torch.tensor(lengths, device=q.device)
    invalid = torch.arange(longest, device=q.device)[None, :] >= counts[:, None]
    sim.masked_fill_(invalid[:, None, :], -torch.inf)
    scores = sim.max(dim=-1).values.sum(dim=-1)
    scores.masked_fill_(counts == 0, 0)
    return scores.cpu().tolist()


def chunked_maxsim(q: torch.Tensor, docs: list[torch.Tensor], chunk_size: int = 32) -> list[float]:
    scores = []
    for start in range(0, len(docs), chunk_size):
        scores.extend(padded_maxsim(q, docs[start:start + chunk_size]))
    return scores


def stage_candidates(emb: torch.Tensor, index: torch.Tensor, ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather candidates on CPU, then upload FP16 tokens with a compact CPU table."""
    counts = index[ids, 1]
    table = torch.stack((counts.cumsum(0) - counts, counts), dim=1)
    packed = torch.cat([emb[int(index[i, 0]):int(index[i, 0] + index[i, 1])] for i in ids])
    return packed.cuda(), table


def measure(fn, repeats: int, queries: int = 1) -> tuple[dict, list]:
    fn()  # Initialize the library workspaces needed by this workload.
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        scores = fn()
        torch.cuda.synchronize()
        durations.append((time.perf_counter() - start) * 1000 / queries)
        assert np.isfinite(np.asarray(scores)).all(), 'Non-finite scores'
    after = torch.cuda.memory_allocated()
    assert after == before, f'Unexpected retained allocations: {before} -> {after}'
    return {
        'resident_allocated_bytes': before,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'extra_peak_bytes': torch.cuda.max_memory_allocated() - before,
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'wall_ms_per_query_samples': durations,
        'wall_ms_per_query_median': statistics.median(durations),
    }, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/scifact'))
    parser.add_argument('--queries', type=int, default=16)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--suite', choices=['all', 'real', 'capacity', 'shapes'], default='all')
    parser.add_argument('--output', type=Path, default=Path('bench/results/baseline-profile.json'))
    args = parser.parse_args()
    if args.queries < 1 or args.repeats < 1:
        parser.error('--queries and --repeats must be positive')
    if not torch.cuda.is_available():
        parser.error('CUDA GPU required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(42)
    np.random.seed(42)
    rows = []
    result = {
        'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
        'nvidia_smi_at_start': subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True).stdout,
        'fp32_matmul_precision': 'highest; TF32 disabled',
        'seed': 42, 'repeats': args.repeats, 'suite': args.suite,
        'timing_scope': 'synchronized wall time, includes preparation and Python score results; excludes loading and stage-1 retrieval',
        'memory_scope': 'warm PyTorch CUDA allocator, not CUDA context/driver/other processes',
        'rows': rows,
    }

    def record(label, fn, expected=None, query_count=1, **details):
        row, scores = measure(fn, args.repeats, query_count)
        if expected is not None:
            np.testing.assert_allclose(scores, expected, rtol=1e-4, atol=1e-4)
            row['max_abs_score_difference'] = float(np.max(np.abs(np.asarray(scores) - np.asarray(expected))))
        row.update(case=label, **details)
        rows.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print(f"{label}: peak {row['peak_allocated_bytes']/2**20:.2f} MiB, extra {row['extra_peak_bytes']/2**20:.2f} MiB, {row['wall_ms_per_query_median']:.3f} ms/query", flush=True)
        return scores

    if args.suite in ('all', 'real', 'capacity'):
        meta = json.loads((args.data_dir / 'meta.json').read_text())
        cpu_c = load_file(str(args.data_dir / 'colbert_corpus.safetensors'))
        cpu_q = load_file(str(args.data_dir / 'colbert_queries.safetensors'))
        q_emb = cpu_q['embeddings'].cuda()
        q_idx = cpu_q['index'].cuda()
        retriever = FaissRetriever.from_dir(args.data_dir)
        _, ids = retriever.search(np.load(args.data_dir / 'stage1_queries.npy'), 512)
        selected = np.sort(np.random.default_rng(42).choice(len(ids), min(args.queries, len(ids)), replace=False))
        result['real_query_indices'] = selected.tolist()
        result['real_query_ids'] = [meta['query_ids'][i] for i in selected]
        result['real_queries_measured'] = len(selected)
        qrels = Qrels({meta['query_ids'][i]: meta['qrels'][meta['query_ids'][i]] for i in selected})
        corpus_tokens = len(cpu_c['embeddings'])
        corpus_docs = len(cpu_c['index'])

        def score_one(q, cids, emb, index, index_cpu, mode):
            if mode == 'sequential':
                return fp16_maxsim_rerank(q, cids, emb, index)
            docs = [emb[int(index_cpu[d, 0]):int(index_cpu[d, 0] + index_cpu[d, 1])] for d in cids]
            return padded_maxsim(q, docs) if mode == 'padded' else chunked_maxsim(q, docs)

        def workload(emb, index, index_cpu, candidate_ids, mode):
            all_scores = []
            for i, cids in zip(selected, candidate_ids):
                off, count = (int(x) for x in q_idx[i])
                q = q_emb[off:off + count]
                if emb is None:
                    staged, table = stage_candidates(cpu_c['embeddings'], cpu_c['index'], cids)
                    staged_index = table.cuda() if mode == 'sequential' else None
                    scores = score_one(q, np.arange(len(cids)), staged, staged_index, table, mode)
                    del staged, table, staged_index
                else:
                    scores = score_one(q, cids, emb, index, index_cpu, mode)
                all_scores.append(scores)
            return all_scores

        references = {}
        for copies in ([1, 4, 14] if args.suite in ('all', 'capacity') else [1]):
            emb = cpu_c['embeddings'].cuda().repeat(copies, 1)
            index_cpu = cpu_c['index'].repeat(copies, 1)
            index_cpu[:, 0] += torch.arange(copies).repeat_interleave(corpus_docs) * corpus_tokens
            index = index_cpu.cuda()
            sizes = [32, 100, 512] if copies == 1 and args.suite in ('all', 'real') else [100]
            for k in sizes:
                cids = ids[selected, :k].copy()
                if copies > 1:
                    cids += (np.arange(cids.size).reshape(cids.shape) % copies) * corpus_docs
                expected = references.get(k) if copies > 1 else None
                for mode in ('sequential', 'padded', 'chunked32'):
                    scores = record(
                        f'real/copies{copies}/K{k}/{mode}',
                        lambda: workload(emb, index, index_cpu, cids, mode),
                        expected, len(selected), family='real' if copies == 1 else 'repeated_corpus',
                        mode=mode, residency='full_corpus', corpus_copies=copies, K=k,
                        corpus_embedding_bytes=emb.numel() * emb.element_size(),
                        candidate_tokens_min=int(index_cpu[cids, 1].min()),
                        candidate_tokens_max=int(index_cpu[cids, 1].max()),
                    )
                    if expected is None:
                        expected = scores
                    if copies == 1:
                        run = {meta['query_ids'][qi]: {meta['doc_ids'][int(di)]: float(sc) for di, sc in zip(docids, ss)} for qi, docids, ss in zip(selected, cids, scores)}
                        rows[-1]['subset_ndcg_at_10'] = float(evaluate(qrels, Run(run), 'ndcg@10'))
                if copies == 1:
                    references[k] = expected
            del emb, index, index_cpu
            gc.collect()
            torch.cuda.empty_cache()
        if args.suite in ('all', 'real'):
            for k in (32, 100, 512):
                for mode in ('sequential', 'padded', 'chunked32'):
                    record(f'real/candidate_upload/K{k}/{mode}',
                           lambda: workload(None, None, None, ids[selected, :k], mode),
                           references[k], len(selected), family='real', mode=mode,
                           residency='candidate_upload', K=k, corpus_copies=1,
                           corpus_embedding_bytes=0)
        del q_emb, q_idx, cpu_c, cpu_q
        gc.collect()
        torch.cuda.empty_cache()

    if args.suite in ('all', 'shapes'):
        # One-variable sweeps plus a combined stress and a long-tail padding case.
        cases = [(100, 32, 256, False), (32, 32, 256, False), (512, 32, 256, False),
                 (2048, 32, 256, False), (100, 8, 256, False), (100, 128, 256, False),
                 (100, 32, 32, False), (100, 32, 1024, False), (100, 32, 4096, False),
                 (512, 128, 4096, False), (512, 32, 4096, True)]
        for k, q_len, d_len, ragged in cases:
            lengths = [d_len] * k if not ragged else [d_len] + [32] * (k - 1)
            q = torch.nn.functional.normalize(torch.randn(q_len, 128, device='cuda'), dim=-1).half()
            emb = torch.nn.functional.normalize(torch.randn(sum(lengths), 128, device='cuda'), dim=-1).half()
            offsets = np.cumsum([0] + lengths[:-1])
            index = torch.tensor(list(zip(offsets, lengths)), device='cuda')
            docs = [emb[int(off):int(off) + length] for off, length in zip(offsets, lengths)]
            candidate_ids = np.arange(k)
            functions = {
                'sequential': lambda: fp16_maxsim_rerank(q, candidate_ids, emb, index),
                'padded': lambda: padded_maxsim(q, docs),
                'chunked32': lambda: chunked_maxsim(q, docs),
            }
            expected = None
            for mode, fn in functions.items():
                scores = record(
                    f'synthetic/K{k}/Q{q_len}/D{d_len}/ragged{int(ragged)}/{mode}', fn, expected,
                    family='synthetic', mode=mode, K=k, Q=q_len, D_max=d_len,
                    document_tokens=sum(lengths), padded_document_tokens=k*d_len,
                    corpus_embedding_bytes=emb.numel()*emb.element_size(), ragged=ragged,
                )
                if expected is None:
                    expected = scores
            del functions, fn, docs, q, emb, index
            gc.collect()
            torch.cuda.empty_cache()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Saved {len(rows)} cases to {args.output}', flush=True)


if __name__ == '__main__':
    main()

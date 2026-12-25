import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from packrank.index import Int4MaxSimIndex


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


@pytest.fixture
def debug_index(tmp_path):
    path = tmp_path / 'corpus.safetensors'
    save_file({'embeddings': torch.arange(384, dtype=torch.float16).reshape(3, 128),
               'index': torch.tensor([[0, 1], [1, 2], [3, 0]], dtype=torch.int64)}, path)
    return Int4MaxSimIndex.from_fp16_debug(path)


@pytest.mark.parametrize('ids_dtype', [torch.int32, torch.int64])
def test_dummy_launch_returns_only_zero_fp32_gpu_scores(debug_index, ids_dtype):
    q = torch.ones((2, 128), dtype=torch.float16, device='cuda')
    ids = torch.tensor([1, 2, 0], dtype=ids_dtype, device='cuda')
    scores = debug_index.score_candidates(q, ids)
    torch.cuda.synchronize()
    assert scores.shape == (3,)
    assert scores.dtype == torch.float32
    assert scores.device == q.device
    assert scores.cpu().tolist() == [0., 0., 0.]


def test_empty_candidate_list_skips_launch(debug_index):
    q = torch.ones((1, 128), dtype=torch.float16, device='cuda')
    scores = debug_index.score_candidates(q, torch.empty(0, dtype=torch.int32, device='cuda'))
    assert scores.shape == (0,)
    assert scores.dtype == torch.float32
    assert scores.device == q.device


def test_empty_first_document_is_safe_to_inspect(debug_index):
    q = torch.ones((1, 128), dtype=torch.float16, device='cuda')
    scores = debug_index.score_candidates(q, torch.tensor([2], device='cuda'))
    assert scores.cpu().tolist() == [0.]


@pytest.mark.parametrize('kind', ['cpu_query', 'fp32_query', 'wrong_dimension', 'strided_query',
                                  'cpu_ids', 'float_ids', 'negative_id', 'out_of_bounds_id'])
def test_invalid_launch_inputs_are_rejected(debug_index, kind):
    q = torch.ones((2, 128), dtype=torch.float16, device='cuda')
    ids = torch.tensor([0], dtype=torch.int32, device='cuda')
    if kind == 'cpu_query':
        q = q.cpu()
    elif kind == 'fp32_query':
        q = q.float()
    elif kind == 'wrong_dimension':
        q = q[:, :64].contiguous()
    elif kind == 'strided_query':
        q = torch.ones((2, 256), dtype=torch.float16, device='cuda')[:, ::2]
    elif kind == 'cpu_ids':
        ids = ids.cpu()
    elif kind == 'float_ids':
        ids = ids.float()
    elif kind == 'negative_id':
        ids[0] = -1
    else:
        ids[0] = 3
    with pytest.raises(ValueError):
        debug_index.score_candidates(q, ids)


def test_debug_loader_rejects_document_ranges_outside_embeddings(tmp_path):
    path = tmp_path / 'bad.safetensors'
    save_file({'embeddings': torch.zeros((1, 128), dtype=torch.float16),
               'index': torch.tensor([[1, 1]], dtype=torch.int64)}, path)
    with pytest.raises(ValueError, match='range'):
        Int4MaxSimIndex.from_fp16_debug(path)


def test_debug_cli_inspects_only_first_query_and_does_not_report_ndcg(tmp_path):
    base = tmp_path / 'fixture'
    base.mkdir()
    save_file({'embeddings': torch.ones((1, 128), dtype=torch.float16),
               'index': torch.tensor([[0, 1]], dtype=torch.int64)}, base / 'colbert_corpus.safetensors')
    save_file({'embeddings': torch.ones((2, 128), dtype=torch.float16),
               'index': torch.tensor([[0, 1], [1, 1]], dtype=torch.int64)}, base / 'colbert_queries.safetensors')
    np.save(base / 'stage1_corpus.npy', np.ones((1, 2), dtype=np.float32))
    np.save(base / 'stage1_queries.npy', np.ones((2, 2), dtype=np.float32))
    (base / 'meta.json').write_text(json.dumps({'doc_ids': ['doc'], 'query_ids': ['first', 'second'],
                                             'qrels': {'first': {'doc': 1}, 'second': {'doc': 1}}}))
    result = subprocess.run([sys.executable, '-m', 'bench.eval_beir', '--stage2', 'debug',
                             '--data-dir', str(tmp_path), '--dataset', 'fixture', '--top-k', '1'],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'qid=first' in result.stdout
    assert 'qid=second' not in result.stdout
    assert 'dummy scores on CPU: [0.0]' in result.stdout
    assert 'nDCG@10:' not in result.stdout
    assert result.stdout.count('query token count:') == 1
    assert len(result.stdout.splitlines()) < 80

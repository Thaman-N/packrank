import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from bench.eval_beir import fp16_maxsim_rerank
from packrank.index import Int4MaxSimIndex


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


@pytest.fixture
def corpus_path(tmp_path):
    torch.manual_seed(11)
    path = tmp_path / 'corpus.safetensors'
    save_file({'embeddings': (torch.randn(8, 128) * 0.1).half(),
               'index': torch.tensor([[0, 3], [3, 0], [3, 5]], dtype=torch.int64)}, path)
    return path


@pytest.mark.parametrize('ids_dtype', [torch.int32, torch.int64])
def test_native_index_scores_selected_documents_in_order_with_duplicates_and_empty_doc(corpus_path, ids_dtype):
    index = Int4MaxSimIndex.from_fp16(corpus_path)
    q = torch.ones((3, 128), dtype=torch.float16, device='cuda')
    ids = torch.tensor([2, 0, 1, 2], dtype=ids_dtype, device='cuda')
    scores = index.score_candidates(q, ids)
    from safetensors.torch import load_file
    data = load_file(str(corpus_path), device='cuda')
    expected = fp16_maxsim_rerank(q, ids.cpu().numpy(), data['embeddings'], data['index'])
    assert scores.shape == (4,)
    assert scores.dtype == torch.float32
    assert scores.device == q.device
    np.testing.assert_allclose(scores.cpu().numpy(), expected, rtol=1e-4, atol=1e-4)
    assert scores[0].item() == scores[3].item()
    assert scores[2].item() == 0.0
    assert scores[0].item() != 0.0


@pytest.mark.parametrize('ids', [[], [1], [1, 1]])
def test_native_index_handles_empty_candidates_and_all_empty_documents(corpus_path, ids):
    index = Int4MaxSimIndex.from_fp16(corpus_path)
    q = torch.ones((1, 128), dtype=torch.float16, device='cuda')
    scores = index.score_candidates(q, torch.tensor(ids, dtype=torch.int32, device='cuda'))
    assert scores.dtype == torch.float32
    assert scores.device == q.device
    assert scores.cpu().tolist() == [0.] * len(ids)


@pytest.mark.parametrize('bad_id', [-1, 3])
def test_native_index_rejects_invalid_candidates_before_launch(corpus_path, bad_id):
    index = Int4MaxSimIndex.from_fp16(corpus_path)
    q = torch.ones((1, 128), dtype=torch.float16, device='cuda')
    with pytest.raises(ValueError, match='Candidate document ID'):
        index.score_candidates(q, torch.tensor([bad_id], device='cuda'))


def test_native_cli_uses_real_scores_and_matches_pytorch_quality(tmp_path):
    base = tmp_path / 'fixture'
    base.mkdir()
    # FAISS initially ranks the irrelevant document first; MaxSim must reverse it.
    save_file({'embeddings': torch.stack((-torch.ones(128), torch.ones(128))).half(),
               'index': torch.tensor([[0, 1], [1, 1]], dtype=torch.int64)}, base / 'colbert_corpus.safetensors')
    save_file({'embeddings': torch.ones((1, 128), dtype=torch.float16),
               'index': torch.tensor([[0, 1]], dtype=torch.int64)}, base / 'colbert_queries.safetensors')
    np.save(base / 'stage1_corpus.npy', np.array([[2., 0.], [1., 0.]], dtype=np.float32))
    np.save(base / 'stage1_queries.npy', np.array([[1., 0.]], dtype=np.float32))
    (base / 'meta.json').write_text(json.dumps({'doc_ids': ['wrong', 'right'], 'query_ids': ['q'],
                                             'qrels': {'q': {'right': 1}}}))
    for stage in ('native', 'fp16'):
        result = subprocess.run([sys.executable, '-m', 'bench.eval_beir', '--stage2', stage,
                                 '--data-dir', str(tmp_path), '--dataset', 'fixture', '--top-k', '2'],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert 'nDCG@10: 1.0000' in result.stdout
        assert 'DEBUG ONLY' not in result.stdout

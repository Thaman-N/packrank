import numpy as np
import pytest
import torch

from bench.profile_baseline import padded_maxsim, chunked_maxsim, stage_candidates
from bench.eval_beir import fp16_maxsim_rerank


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_padding_cannot_beat_negative_tokens_and_empty_docs_score_zero(device):
    q = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.float16, device=device)
    docs = [torch.tensor([[-1., -2.]], dtype=torch.float16, device=device),
            torch.tensor([[-3., -4.], [-2., -1.]], dtype=torch.float16, device=device),
            torch.empty((0, 2), dtype=torch.float16, device=device)]
    assert padded_maxsim(q, docs) == [-3., -3., 0.]
    assert chunked_maxsim(q, docs, 2) == [-3., -3., 0.]
    assert padded_maxsim(q, []) == []
    assert padded_maxsim(q, docs[2:]) == [0.]


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_batched_variants_match_existing_fp32_scorer_in_candidate_order(device):
    torch.manual_seed(7)
    q = torch.randn(7, 16, dtype=torch.float16, device=device)
    emb = torch.randn(12, 16, dtype=torch.float16, device=device)
    index = torch.tensor([[0, 3], [3, 0], [3, 5], [8, 4]], device=device)
    ids = np.array([3, 0, 2, 1, 3])
    docs = [emb[int(index[i, 0]):int(index[i, 0] + index[i, 1])] for i in ids]
    expected = fp16_maxsim_rerank(q, ids, emb, index)
    np.testing.assert_allclose(padded_maxsim(q, docs), expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(chunked_maxsim(q, docs, 2), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_candidate_upload_preserves_order_duplicates_and_empty_documents():
    emb = torch.arange(6, dtype=torch.float16).reshape(3, 2)
    index = torch.tensor([[0, 1], [1, 2], [3, 0]])
    staged, table = stage_candidates(emb, index, np.array([1, 2, 0, 1]))
    assert staged.device.type == 'cuda'
    assert staged.cpu().tolist() == [[2., 3.], [4., 5.], [0., 1.], [2., 3.], [4., 5.]]
    assert table.tolist() == [[0, 2], [2, 0], [2, 1], [3, 2]]

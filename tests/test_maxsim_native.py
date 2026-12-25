import pytest
import torch
import triton

from packrank.kernel import maxsim_native


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('shared_docs', [False, True])
@pytest.mark.parametrize('negative_only', [False, True])
def test_upstream_maxsim_matches_fp32_reference_with_tile_tails_and_empty_docs(shared_docs, negative_only):
    torch.manual_seed(13)
    nq, candidates, lq, ld, dim = 2, 3, 35, 70, 80
    q = (torch.randn(nq, lq, dim, device='cuda') * 0.1).half()
    shape = (candidates, ld, dim) if shared_docs else (nq, candidates, ld, dim)
    docs = (torch.randn(shape, device='cuda') * 0.1).half()
    lengths = torch.tensor([70, 3, 0] if shared_docs else [[70, 3, 0], [1, 65, 33]],
                           dtype=torch.int32, device='cuda')
    if negative_only:
        q.fill_(1)
        docs.fill_(-1)
    flat_docs = docs.reshape(-1, ld, dim)
    scores = torch.empty((nq, candidates), dtype=torch.float32, device='cuda')
    maxsim_native[(nq * candidates,)](
        q, flat_docs, lengths, scores, nq, candidates, lq, ld, dim, triton.next_power_of_2(dim),
        *q.stride(), *flat_docs.stride(), *scores.stride(), shared_docs=shared_docs,
    )
    similarities = torch.matmul(q[:, None].float(), docs.float().transpose(-1, -2))
    invalid = torch.arange(ld, device='cuda') >= lengths[..., None]
    similarities.masked_fill_(invalid.unsqueeze(-2), -torch.inf)
    expected = similarities.max(dim=-1).values.sum(dim=-1)
    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, expected, rtol=1e-4, atol=1e-4)

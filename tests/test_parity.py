import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from safetensors.torch import load_file, save_file
import torch

from packrank.index import Int4MaxSimIndex
from packrank.pack import FORMAT, build_index
from packrank.reference import score_candidates_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


@pytest.fixture
def packed_path(tmp_path):
    torch.manual_seed(27)
    lengths = [0, 1, 3, 65, 129]
    offsets = np.cumsum([0] + lengths[:-1]).tolist()
    source, target = tmp_path / 'fp16.safetensors', tmp_path / 'int4.safetensors'
    save_file({'embeddings': (torch.randn(sum(lengths), 128) * 0.1).half(),
               'index': torch.tensor(list(zip(offsets, lengths)), dtype=torch.int64)}, source)
    build_index(source, target)
    return target


@pytest.mark.parametrize('query_tokens', [1, 35, 128])
@pytest.mark.parametrize('ids_dtype', [torch.int32, torch.int64])
def test_fused_int4_matches_unpacked_fp32_oracle(packed_path, query_tokens, ids_dtype):
    index = Int4MaxSimIndex.from_packed(packed_path)
    torch.manual_seed(10)
    q = (torch.randn(query_tokens, 128, device='cuda') * 0.1).half()
    ids = torch.tensor([4, 0, 2, 3, 1, 4], dtype=ids_dtype, device='cuda')
    actual = index.score_candidates(q, ids)
    data = load_file(str(packed_path), device='cuda')
    expected = score_candidates_reference(q, data['packed'], data['scales'], data['index'], ids)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    assert actual.dtype == torch.float32 and actual.shape == (6,) and actual.device == q.device
    assert actual[1].item() == 0.0
    assert actual[0].item() == actual[-1].item()


def test_negative_scores_are_not_replaced_by_masked_zero_padding(tmp_path):
    source, target = tmp_path / 'src.safetensors', tmp_path / 'packed.safetensors'
    save_file({'embeddings': -torch.ones((3, 128), dtype=torch.float16) * 7,
               'index': torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)}, source)
    build_index(source, target)
    index = Int4MaxSimIndex.from_packed(target)
    q = torch.ones((3, 128), dtype=torch.float16, device='cuda')
    actual = index.score_candidates(q, torch.tensor([0, 1], dtype=torch.int32, device='cuda'))
    assert actual.cpu().tolist() == [-2688., -2688.]


def test_empty_candidates_and_invalid_ids(packed_path):
    index = Int4MaxSimIndex.from_packed(packed_path)
    q = torch.ones((1, 128), dtype=torch.float16, device='cuda')
    assert index.score_candidates(q, torch.empty(0, dtype=torch.int32, device='cuda')).shape == (0,)
    for bad in (-1, 5):
        with pytest.raises(ValueError, match='Candidate document ID'):
            index.score_candidates(q, torch.tensor([bad], device='cuda'))


def test_zero_token_corpus_scores_empty_documents_without_loading_null_buffers(tmp_path):
    source, target = tmp_path / 'empty.safetensors', tmp_path / 'empty-int4.safetensors'
    save_file({'embeddings': torch.empty((0, 128), dtype=torch.float16),
               'index': torch.zeros((2, 2), dtype=torch.int64)}, source)
    build_index(source, target)
    index = Int4MaxSimIndex.from_packed(target)
    q = torch.ones((1, 128), dtype=torch.float16, device='cuda')
    scores = index.score_candidates(q, torch.tensor([1, 0], dtype=torch.int32, device='cuda'))
    assert scores.cpu().tolist() == [0., 0.]
    q[0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        index.score_candidates(q, torch.tensor([0], device='cuda'))


@pytest.mark.parametrize('kind', ['version', 'missing_tensor', 'packed_shape', 'packed_dtype', 'scale_shape',
                                  'scale_dtype', 'zero_scale', 'nan_scale', 'bad_range', 'cpu_device'])
def test_malformed_packed_indexes_fail_before_launch(tmp_path, kind):
    packed = torch.full((1, 64), 0x88, dtype=torch.uint8)
    scales = torch.ones(1, dtype=torch.float16)
    table = torch.tensor([[0, 1]], dtype=torch.int64)
    metadata = {'format': FORMAT}
    if kind == 'version':
        metadata['format'] = 'unknown'
    elif kind == 'packed_shape':
        packed = packed[:, :63].contiguous()
    elif kind == 'packed_dtype':
        packed = packed.int()
    elif kind == 'scale_shape':
        scales = torch.ones(2, dtype=torch.float16)
    elif kind == 'scale_dtype':
        scales = scales.float()
    elif kind == 'zero_scale':
        scales.zero_()
    elif kind == 'nan_scale':
        scales[0] = float('nan')
    elif kind == 'bad_range':
        table[0, 1] = 2
    path = tmp_path / 'bad.safetensors'
    tensors = {'packed': packed, 'scales': scales, 'index': table}
    if kind == 'missing_tensor':
        del tensors['scales']
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError):
        Int4MaxSimIndex.from_packed(path, device='cpu' if kind == 'cpu_device' else 'cuda')


def test_int4_evaluator_runs_real_reranking(tmp_path):
    base = tmp_path / 'fixture'
    base.mkdir()
    source, target = base / 'colbert_corpus.safetensors', base / 'int4.safetensors'
    save_file({'embeddings': torch.stack((-torch.ones(128), torch.ones(128))).half(),
               'index': torch.tensor([[0, 1], [1, 1]], dtype=torch.int64)}, source)
    save_file({'embeddings': torch.ones((1, 128), dtype=torch.float16),
               'index': torch.tensor([[0, 1]], dtype=torch.int64)}, base / 'colbert_queries.safetensors')
    build_index(source, target)
    np.save(base / 'stage1_corpus.npy', np.array([[2., 0.], [1., 0.]], dtype=np.float32))
    np.save(base / 'stage1_queries.npy', np.array([[1., 0.]], dtype=np.float32))
    (base / 'meta.json').write_text(json.dumps({'doc_ids': ['wrong', 'right'], 'query_ids': ['q'],
                                             'qrels': {'q': {'right': 1}}}))
    result = subprocess.run([sys.executable, '-m', 'bench.eval_beir', '--stage2', 'int4',
                             '--packed-index', str(target), '--data-dir', str(tmp_path),
                             '--dataset', 'fixture', '--top-k', '2'], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stderr
    assert 'Stage-2: int4' in result.stdout and 'nDCG@10: 1.0000' in result.stdout
    report_path = tmp_path / 'quality.json'
    comparison = subprocess.run([sys.executable, '-m', 'bench.evaluate_int4', '--data-dir', str(base),
                                 '--packed-index', str(target), '--top-k', '2', '--output', str(report_path)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60)
    assert comparison.returncode == 0, comparison.stderr
    report = json.loads(report_path.read_text())
    by_method = {row['method']: row for row in report['results']}
    assert by_method['int4']['ndcg@10'] == 1.0
    assert by_method['quantized_reference']['ndcg@10'] == 1.0
    assert by_method['stage1']['ndcg@10'] < 1.0
    assert report['storage']['fp16_embedding_bytes'] == 512
    assert report['storage']['int4_embedding_bytes'] == 132
    zero_path = tmp_path / 'zero-quality.json'
    zero = subprocess.run([sys.executable, '-m', 'bench.evaluate_int4', '--data-dir', str(base),
                           '--packed-index', str(target), '--top-k', '1', '--output', str(zero_path)],
                          cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60)
    assert zero.returncode == 0, zero.stderr
    assert json.loads(zero_path.read_text())['paired_comparisons'][0]['relative_ndcg_change_percent'] is None
    memory_path = tmp_path / 'memory.json'
    benchmark = subprocess.run([sys.executable, '-m', 'bench.bench_gpu', '--data-dir', str(base),
                                '--packed-index', str(target), '--method', 'int4', '--top-k', '2',
                                '--queries', '1', '--corpus-copies', '2', '--output', str(memory_path)],
                               cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60)
    assert benchmark.returncode == 0, benchmark.stderr
    memory = json.loads(memory_path.read_text())
    assert memory['embedding_bytes'] == 264
    assert memory['index_bytes'] == 64
    assert memory['peak_allocated_bytes'] >= memory['resident_allocated_bytes']
    assert memory['repeat_score_max_abs_difference'] < 1e-5

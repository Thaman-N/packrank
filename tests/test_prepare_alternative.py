import pytest
from safetensors.torch import load_file
import torch

from bench.prepare_alternative import encode_cached, save_embeddings, select_texts


def test_select_texts_uses_baseline_ids_not_dataset_iteration_order():
    rows = [{'_id': 'b', 'title': 'B', 'text': 'second'}, {'_id': 'a', 'title': 'A', 'text': 'first'}]
    assert select_texts(rows, ['a', 'b'], is_corpus=True) == ['A first', 'B second']
    assert select_texts(rows, ['b'], is_corpus=False) == ['second']
    with pytest.raises(ValueError, match='missing'):
        select_texts(rows, ['missing'], is_corpus=True)


def test_save_embeddings_preserves_ragged_offsets_and_refuses_overwrite(tmp_path):
    path = tmp_path / 'embeddings.safetensors'
    vectors = [torch.ones((2, 128)), torch.empty((0, 128)), torch.full((1, 128), -1.)]
    stats = save_embeddings(path, vectors)
    data = load_file(str(path))
    assert data['embeddings'].shape == (3, 128) and data['embeddings'].dtype == torch.float16
    assert data['index'].tolist() == [[0, 2], [2, 0], [2, 1]]
    assert data['embeddings'][:, 0].tolist() == [1., 1., -1.]
    assert stats['tokens'] == 3
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_embeddings(path, vectors)
    assert path.read_bytes() == before


def test_encode_cached_resumes_without_reencoding_completed_chunks(tmp_path):
    calls = []

    def encode(texts):
        calls.append(len(texts))
        return [torch.full((1, 128), float(t)) for t in texts]

    texts = [str(i) for i in range(65)]
    result = encode_cached(texts, encode, tmp_path)
    assert calls == [64, 1]
    assert [t[0, 0].item() for t in result] == list(range(65))
    calls.clear()
    result = encode_cached(texts, encode, tmp_path)
    assert calls == [] and len(result) == 65


@pytest.mark.parametrize('bad', [torch.zeros((1, 64)), torch.full((1, 128), float('nan'))])
def test_save_embeddings_rejects_incompatible_or_nonfinite_vectors(tmp_path, bad):
    with pytest.raises(ValueError):
        save_embeddings(tmp_path / 'bad.safetensors', [bad])

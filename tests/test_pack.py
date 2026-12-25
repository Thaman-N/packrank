import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from packrank.pack import build_index, quantize_int4
from packrank.reference import unpack_int4


def test_literal_adjacent_nibbles_and_roundtrip():
    x = torch.zeros((1, 128), dtype=torch.float16)
    x[0, :5] = torch.tensor([-7., -3., 0., 2., 7.])
    packed, scales = quantize_int4(x)
    assert packed.shape == (1, 64) and packed.dtype == torch.uint8
    assert scales.dtype == torch.float16 and scales.tolist() == [1.]
    assert packed[0, :3].tolist() == [0x51, 0xA8, 0x8F]
    torch.testing.assert_close(unpack_int4(packed, scales), x.float(), rtol=0, atol=0)


def test_zero_and_smallest_fp16_values_have_finite_nonzero_scales():
    x = torch.zeros((2, 128), dtype=torch.float16)
    x[1, 0] = 2. ** -24
    packed, scales = quantize_int4(x)
    assert packed[0].tolist() == [0x88] * 64
    assert scales[0].item() == 1.
    assert torch.isfinite(scales).all() and (scales > 0).all()
    torch.testing.assert_close(unpack_int4(packed, scales), x.float(), rtol=0, atol=0)


def test_error_is_bounded_by_half_the_stored_scale_without_clipping():
    torch.manual_seed(9)
    x = torch.randn((13, 128)) * 0.1
    packed, scales = quantize_int4(x)
    reconstructed = unpack_int4(packed, scales)
    # Rounded-down scales can clip absmax slightly; allow that rounding separately.
    bound = scales.float()[:, None] * (0.5 + 7 * torch.finfo(torch.float16).eps)
    assert ((reconstructed - x).abs() <= bound).all()


@pytest.mark.parametrize('kind', ['nan', 'inf', 'integer', 'wrong_dimension', 'scale_overflow'])
def test_invalid_quantizer_inputs_fail(kind):
    x = torch.zeros((1, 128))
    if kind == 'nan':
        x[0, 0] = float('nan')
    elif kind == 'inf':
        x[0, 0] = float('inf')
    elif kind == 'integer':
        x = x.long()
    elif kind == 'wrong_dimension':
        x = x[:, :64]
    else:
        x[0, 0] = 1e10
    with pytest.raises(ValueError):
        quantize_int4(x)


def test_builder_preserves_ranges_and_does_not_clobber_files(tmp_path):
    source, output = tmp_path / 'source.safetensors', tmp_path / 'int4.safetensors'
    x = torch.ones((3, 128), dtype=torch.float16)
    table = torch.tensor([[0, 1], [1, 0], [1, 2]], dtype=torch.int64)
    save_file({'embeddings': x, 'index': table}, source)
    original = source.read_bytes()
    build_index(source, output)
    with safe_open(output, framework='pt') as f:
        assert f.metadata()['format'] == 'packrank-int4-v1'
        assert f.get_tensor('packed').shape == (3, 64)
        assert f.get_tensor('scales').shape == (3,)
        assert f.get_tensor('index').tolist() == table.tolist()
    saved = output.read_bytes()
    with pytest.raises(FileExistsError):
        build_index(source, output)
    with pytest.raises(FileExistsError):
        build_index(source, source)
    assert output.read_bytes() == saved and source.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ['int4.safetensors', 'source.safetensors']


def test_empty_integer_corpus_still_requires_floating_point_schema(tmp_path):
    source = tmp_path / 'empty.safetensors'
    save_file({'embeddings': torch.empty((0, 128), dtype=torch.int64),
               'index': torch.empty((0, 2), dtype=torch.int64)}, source)
    with pytest.raises(ValueError):
        build_index(source, tmp_path / 'out.safetensors')


@pytest.mark.parametrize('table', [[[0, -1]], [[-1, 1]], [[1, 1]], [[2, 0]], [[0, 2**63 - 1]]])
def test_builder_rejects_ranges_outside_corpus(tmp_path, table):
    source = tmp_path / 'bad.safetensors'
    save_file({'embeddings': torch.zeros((1, 128), dtype=torch.float16),
               'index': torch.tensor(table, dtype=torch.int64)}, source)
    with pytest.raises(ValueError, match='range'):
        build_index(source, tmp_path / 'out.safetensors')
    assert not (tmp_path / 'out.safetensors').exists()

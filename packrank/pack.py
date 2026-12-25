"""Versioned, per-token symmetric INT4 document storage (adjacent dimensions)."""
import argparse
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

FORMAT = "packrank-int4-v1"


def validate_index(index: torch.Tensor, total_tokens: int) -> None:
    if index.dtype != torch.int64 or index.ndim != 2 or index.shape[1] != 2:
        raise ValueError("Document index must be INT64 [documents, 2]")
    if ((index < 0).any() or (index[:, 0] > total_tokens).any()
            or (index[:, 1] > total_tokens - index[:, 0]).any()):
        raise ValueError("Document token range is outside the embedding buffer")


def quantize_int4(embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return uint8 [tokens,64] and FP16 [tokens]; even dims are low nibbles."""
    if (embeddings.ndim != 2 or embeddings.shape[1] != 128
            or embeddings.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("Embeddings must be floating-point [tokens, 128]")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Embeddings must be finite")
    values = embeddings.float()
    absmax = values.abs().amax(dim=1)
    # Keep even the smallest FP16 inputs representable without a zero scale.
    minimum = torch.finfo(torch.float16).tiny * torch.finfo(torch.float16).eps
    scales = torch.where(absmax == 0, 1.0, (absmax / 7).clamp_min(minimum)).half()
    if not torch.isfinite(scales).all():
        raise ValueError("Per-token scale cannot be represented in FP16")
    codes = (values / scales.float()[:, None]).round().clamp(-7, 7).to(torch.int16) + 8
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed.contiguous(), scales.contiguous()


def build_index(source: str | Path, output: str | Path) -> None:
    """Quantize existing safetensors in bounded CPU chunks; never overwrite files."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with safe_open(str(source), framework="pt", device="cpu") as f:
        embeddings, index = f.get_tensor("embeddings"), f.get_tensor("index")
        if (embeddings.ndim != 2 or embeddings.shape[1] != 128
                or embeddings.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("Embeddings must be floating-point [tokens, 128]")
        validate_index(index, len(embeddings))
        packed = torch.empty((len(embeddings), 64), dtype=torch.uint8)
        scales = torch.empty(len(embeddings), dtype=torch.float16)
        for start in range(0, len(embeddings), 65536):
            stop = min(start + 65536, len(embeddings))
            packed[start:stop], scales[start:stop] = quantize_int4(embeddings[start:stop])
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            save_file({"packed": packed, "scales": scales, "index": index}, str(temporary),
                      metadata={"format": FORMAT})
            # Publish a complete file atomically without replacing an existing destination.
            os.link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_index(args.source, args.output)
    print(f"Packed index saved to {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

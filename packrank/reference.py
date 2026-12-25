"""Unpacking / PyTorch oracle only: intentionally NOT memory-bounded inference."""
import torch


def unpack_int4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Reconstruct FP32 document vectors, without an extra FP16 rounding step."""
    if (packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] != 64
            or scales.dtype != torch.float16 or scales.shape != (len(packed),)
            or scales.device != packed.device):
        raise ValueError("Expected uint8 [tokens,64] and same-device FP16 [tokens] scales")
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Scales must be positive and finite")
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(len(packed), 128)
    return (codes.float() - 8) * scales.float()[:, None]


def score_candidates_reference(query: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
                               index: torch.Tensor, candidate_ids: torch.Tensor) -> torch.Tensor:
    """Slow independent oracle over fully unpacked vectors; empty documents score 0."""
    documents = unpack_int4(packed, scales)
    scores = []
    for doc_id in candidate_ids.cpu().tolist():
        if doc_id < 0 or doc_id >= len(index):
            raise ValueError("Candidate document ID is outside the document index")
        offset, count = index[doc_id].tolist()
        if count == 0:
            scores.append(torch.zeros((), dtype=torch.float32, device=query.device))
        else:
            sim = query.float() @ documents[offset:offset + count].T
            scores.append(sim.max(dim=-1).values.sum())
    return torch.stack(scores) if scores else torch.empty(0, dtype=torch.float32, device=query.device)

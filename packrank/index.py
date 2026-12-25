from pathlib import Path
import torch
import triton
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn.utils.rnn import pad_sequence

from packrank.pack import FORMAT, validate_index


class Int4MaxSimIndex:
    """FP16 baselines and memory-bounded, packed INT4 ColBERT inference."""

    @classmethod
    def from_packed(cls, index_path: str | Path, device: str = "cuda") -> "Int4MaxSimIndex":
        """Mmap versioned packed arrays on CPU, then upload without dequantization."""
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Triton scoring requires a CUDA device")
        with safe_open(str(index_path), framework="pt", device="cpu") as f:
            if (f.metadata() or {}).get("format") != FORMAT:
                raise ValueError("Unsupported packed index format")
            if set(f.keys()) != {"packed", "scales", "index"}:
                raise ValueError("Packed index requires packed, scales and index tensors")
            packed, scales, index = f.get_tensor("packed"), f.get_tensor("scales"), f.get_tensor("index")
            if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] != 64:
                raise ValueError("Packed embeddings must be uint8 [tokens,64]")
            if scales.dtype != torch.float16 or scales.shape != (len(packed),):
                raise ValueError("Scales must be FP16 [tokens]")
            if not torch.isfinite(scales).all() or (scales <= 0).any():
                raise ValueError("Scales must be positive and finite")
            validate_index(index, len(packed))
            instance = cls()
            instance._packed = packed.to(device).contiguous()
            instance._scales = scales.to(device).contiguous()
            instance._index = index.to(device).contiguous()
        return instance

    @classmethod
    def from_fp16(cls, index_path: str | Path, device: str = "cuda") -> "Int4MaxSimIndex":
        """Load the existing concatenated FP16 corpus, retaining CPU ranges for padding."""
        data = load_file(str(index_path), device="cpu")
        embeddings, index = data["embeddings"], data["index"]
        if embeddings.dtype != torch.float16 or embeddings.ndim != 2 or embeddings.shape[1] != 128:
            raise ValueError("Corpus embeddings must be FP16 [total_tokens, 128]")
        if index.dtype != torch.int64 or index.ndim != 2 or index.shape[1] != 2:
            raise ValueError("Document index must be INT64 [documents, 2]")
        if (index < 0).any() or (index[:, 0] > len(embeddings)).any() or (index[:, 1] > len(embeddings) - index[:, 0]).any():
            raise ValueError("Document token range is outside the embedding buffer")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Triton scoring requires a CUDA device")
        instance = cls()
        instance._embeddings = embeddings.to(device).contiguous()
        instance._index = index.to(device).contiguous()
        instance._ranges = index
        instance._debug = False
        return instance

    @classmethod
    def from_fp16_debug(cls, index_path: str | Path, device: str = "cuda") -> "Int4MaxSimIndex":
        """Inspection-only variant of the FP16 loader; scores are dummy zeros."""
        instance = cls.from_fp16(index_path, device)
        instance._debug = True
        print(f"[disk -> GPU] {index_path}: embeddings and document offset/count table", flush=True)
        return instance

    def score_candidates(
        self,
        query_embeddings: torch.Tensor,   # [Q_tokens, 128], fp16, CUDA
        candidate_ids: torch.Tensor,      # [K], int32/int64, CUDA
    ) -> torch.Tensor:                    # [K], fp32 scores
        """One FP32 score per candidate; packed inputs never become global FP16 tensors."""
        if not hasattr(self, "_index"):
            raise ValueError("Load an index with from_packed(), from_fp16(), or from_fp16_debug()")
        index = self._index
        if (query_embeddings.device != index.device or query_embeddings.dtype != torch.float16
                or query_embeddings.ndim != 2 or query_embeddings.shape[1] != 128
                or query_embeddings.shape[0] == 0 or not query_embeddings.is_contiguous()):
            raise ValueError("Query must be contiguous FP16 [positive_query_tokens, 128] on the corpus CUDA device")
        if (candidate_ids.device != index.device or candidate_ids.dtype not in (torch.int32, torch.int64)
                or candidate_ids.ndim != 1 or not candidate_ids.is_contiguous()):
            raise ValueError("Candidate IDs must be contiguous INT32/INT64 [K] on the corpus CUDA device")
        if candidate_ids.numel() and (candidate_ids.min().item() < 0 or candidate_ids.max().item() >= len(index)):
            raise ValueError("Candidate document ID is outside the document index")

        if hasattr(self, "_packed"):
            from packrank.kernel import int4_maxsim

            if not torch.isfinite(query_embeddings).all():
                raise ValueError("Query embeddings must be finite")
            scores = torch.empty(candidate_ids.numel(), dtype=torch.float32, device=index.device)
            if scores.numel():
                with torch.cuda.device(index.device):
                    int4_maxsim[(scores.numel(),)](
                        query_embeddings, self._packed, self._scales, index, candidate_ids, scores,
                        QUERY_TOKENS=query_embeddings.shape[0],
                    )
            return scores

        embeddings = self._embeddings
        if not self._debug:
            from packrank.kernel import maxsim_native

            count = candidate_ids.numel()
            ranges = self._ranges[candidate_ids.cpu().long()]
            if count == 0 or ranges[:, 1].max().item() == 0:
                return torch.zeros(count, dtype=torch.float32, device=embeddings.device)
            documents = [embeddings[off:off + length] for off, length in ranges.tolist()]
            padded = pad_sequence(documents, batch_first=True)
            lengths = ranges[:, 1].to(device=embeddings.device, dtype=torch.int32).contiguous()

            # Adapted from Flash-MaxSim's direct wrapper / _launch_fwd small inference branch.
            # Apache-2.0; source commit and license are recorded beside maxsim_native in kernel.py.
            query = query_embeddings.unsqueeze(0).contiguous()
            scores = torch.empty((1, count), dtype=torch.float32, device=query.device)
            maxsim_native[(count,)](
                query, padded, lengths, scores,
                1, count, query.shape[1], padded.shape[1], query.shape[2], triton.next_power_of_2(query.shape[2]),
                *query.stride(), *padded.stride(), *scores.stride(), shared_docs=True,
            )
            # Match the existing PyTorch baseline's empty-document convention.
            scores.masked_fill_(lengths[None, :] == 0, 0.0)
            return scores.squeeze(0)

        from packrank.kernel import debug_inputs_kernel

        scores = torch.empty(candidate_ids.numel(), dtype=torch.float32, device=embeddings.device)
        print("[Python -> Triton] DEBUG ONLY: no scoring; every output will be zero", flush=True)
        for name, tensor in (("query_ptr", query_embeddings), ("document_ptr", embeddings),
                             ("index_ptr", index), ("candidate_ptr", candidate_ids), ("score_ptr", scores)):
            print(f"  {name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}, "
                  f"stride={tensor.stride()}, GPU address={hex(tensor.data_ptr())}", flush=True)
        print(f"  query_tokens={query_embeddings.shape[0]} (integer), EMBED_DIM=128 (compile-time integer)", flush=True)
        print(f"  launch grid=({scores.numel()},): one program per candidate; only program 0 prints", flush=True)
        if scores.numel():
            debug_inputs_kernel[(scores.numel(),)](
                query_embeddings, embeddings, index, candidate_ids, scores,
                query_embeddings.shape[0], EMBED_DIM=128,
            )
            # Debug-only synchronization makes device prints finish before returning to Python.
            torch.cuda.synchronize(embeddings.device)
        print("[Triton -> Python] returning the same FP32 GPU output buffer, now filled with zeros", flush=True)
        return scores
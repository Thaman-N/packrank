"""Debug, native floating-point, and fused ragged INT4 MaxSim kernels."""
import triton
import triton.language as tl


@triton.jit
def debug_inputs_kernel(
    query_ptr, document_ptr, index_ptr, candidate_ptr, score_ptr,
    query_tokens,
    EMBED_DIM: tl.constexpr,
):
    slot = tl.program_id(0)
    # Outputs go into the caller's GPU buffer; a Triton kernel does not return a tensor.
    tl.store(score_ptr + slot, 0.0)

    # Debug-print guard: CUDA thread ID avoids printing the same scalar from every thread.
    thread_id = tl.inline_asm_elementwise(
        "mov.u32 $0, %tid.x;", constraints="=r", args=[],
        dtype=tl.int32, is_pure=False, pack=1,
    )
    if (slot == 0) & (thread_id == 0):
        document_id = tl.load(candidate_ptr)
        token_offset = tl.load(index_ptr + document_id * 2)
        token_count = tl.load(index_ptr + document_id * 2 + 1)
        query_0 = tl.load(query_ptr)
        query_1 = tl.load(query_ptr + 1)
        document_0 = tl.load(document_ptr + token_offset * EMBED_DIM, mask=token_count > 0, other=0.0)
        document_1 = tl.load(document_ptr + token_offset * EMBED_DIM + 1, mask=token_count > 0, other=0.0)
        tl.device_print('query token count:', query_tokens)
        tl.device_print('first candidate: document_id, token_offset, token_count:',
                        document_id, token_offset, token_count)
        tl.device_print('query token 0, dimensions 0 and 1 (FP16 loaded, FP32 display):',
                        query_0.to(tl.float32), query_1.to(tl.float32))
        tl.device_print('document token 0, dimensions 0 and 1 (zeros if empty):',
                        document_0.to(tl.float32), document_1.to(tl.float32))


# def maxsim(query, document):
#     # query:    [query_tokens, embedding_dim]
#     # document: [document_tokens, embedding_dim]
#     score = 0.0

#     for query_token in query:
#         best_similarity = float("-inf")

#         for document_token in document:
#             similarity = 0.0

#             # Dot product of the two token vectors.
#             for dim in range(len(query_token)):
#                 similarity += query_token[dim] * document_token[dim]

#             best_similarity = max(best_similarity, similarity)

#         score += best_similarity

#     return score


# From roipony/flash-maxsim, Apache-2.0; see licenses/Apache-2.0.txt.
# https://github.com/roipony/flash-maxsim/blob/48ed5f5f7bd388838edacb7060148e7344442e26/flash_maxsim/flash_maxsim.py
# Original: _maxsim_fwd_kernel_small. Only the function name is changed.
# This uses padded documents and lengths, NOT our corpus/index/candidate-pointer interface.
@triton.jit
def maxsim_native(
    Q_ptr, D_ptr, lengths_ptr, scores_ptr,
    Nq, B,
    Lq: tl.constexpr, Ld, d: tl.constexpr, d_pad: tl.constexpr,
    stride_q_n, stride_q_l, stride_q_d,
    stride_d_b, stride_d_l, stride_d_d,
    stride_s_n, stride_s_b,
    shared_docs: tl.constexpr,
    BLOCK_Q: tl.constexpr = 32, BLOCK_D: tl.constexpr = 64,
):
    pid = tl.program_id(0)
    if shared_docs:
        doc_idx = pid // Nq
        q_idx = pid % Nq
    else:
        q_idx = pid // B
        doc_idx = pid % B
    if q_idx >= Nq:
        return

    # Cast to int64 to avoid int32 overflow in pointer arithmetic at large N
    # (doc_idx * stride_d_b can exceed INT32_MAX when N*Ld*d > 2^31)
    d_batch = tl.cast(doc_idx if shared_docs else q_idx * B + doc_idx, tl.int64)
    doc_len = tl.load(lengths_ptr + d_batch).to(tl.int32)

    k_off = tl.arange(0, d_pad)
    k_mask = k_off < d
    score_acc = tl.zeros([], dtype=tl.float32)

    for q_start in tl.static_range(0, Lq, BLOCK_Q):
        q_off = q_start + tl.arange(0, BLOCK_Q)
        q_valid = q_off < Lq

        Q_block = tl.load(
            Q_ptr + q_idx * stride_q_n + q_off[:, None] * stride_q_l + k_off[None, :] * stride_q_d,
            mask=q_valid[:, None] & k_mask[None, :], other=0.0,
        ).to(Q_ptr.dtype.element_ty)

        m = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)

        for d_start in range(0, Ld, BLOCK_D):
            d_off = d_start + tl.arange(0, BLOCK_D)
            d_valid = d_off < doc_len

            D_block = tl.load(
                D_ptr + d_batch * stride_d_b + d_off[:, None] * stride_d_l + k_off[None, :] * stride_d_d,
                mask=d_valid[:, None] & k_mask[None, :], other=0.0,
            ).to(D_ptr.dtype.element_ty)

            S = tl.dot(Q_block, tl.trans(D_block))
            S = tl.where(d_valid[None, :], S, float("-inf"))
            m = tl.maximum(m, tl.max(S, axis=1))

        m = tl.where(q_valid, m, 0.0)
        score_acc += tl.sum(m)

    tl.store(scores_ptr + q_idx * stride_s_n + doc_idx * stride_s_b, score_acc)


# Packed ragged variant of the Apache-2.0 MaxSim pattern attributed above.
@triton.jit
def int4_maxsim(
    query_ptr, packed_ptr, scale_ptr, index_ptr, candidate_ptr, score_ptr,
    QUERY_TOKENS: tl.constexpr,
    BLOCK_Q: tl.constexpr = 32,
    BLOCK_D: tl.constexpr = 64,
):
    """One ragged document per program; no global unpacked or similarity buffers."""
    slot = tl.program_id(0)
    document_id = tl.load(candidate_ptr + slot).to(tl.int64)
    token_offset = tl.load(index_ptr + document_id * 2)
    token_count = tl.load(index_ptr + document_id * 2 + 1)
    score = tl.zeros((), dtype=tl.float32)
    if token_count > 0:
        dims = tl.arange(0, 128)
        byte_dims = tl.arange(0, 64)
        for q_start in tl.static_range(0, QUERY_TOKENS, BLOCK_Q):
            q_rows = q_start + tl.arange(0, BLOCK_Q)
            query = tl.load(query_ptr + q_rows[:, None] * 128 + dims[None, :],
                            mask=q_rows[:, None] < QUERY_TOKENS, other=0.0)
            best = tl.full((BLOCK_Q,), float("-inf"), tl.float32)
            for d_start in range(0, token_count, BLOCK_D):
                d_rows = d_start + tl.arange(0, BLOCK_D)
                valid = d_rows < token_count
                tokens = token_offset + d_rows
                packed = tl.load(packed_ptr + tokens[:, None] * 64 + byte_dims[None, :],
                                 mask=valid[:, None], other=0x88)
                low = (packed & 15).to(tl.int16) - 8
                high = (packed >> 4).to(tl.int16) - 8
                document = tl.interleave(low, high).to(tl.float16)
                scales = tl.load(scale_ptr + tokens, mask=valid, other=0.0).to(tl.float32)
                similarities = tl.dot(query, tl.trans(document))
                # Scales differ per document token, so apply them before the maximum.
                similarities = similarities * scales[None, :]
                similarities = tl.where(valid[None, :], similarities, float("-inf"))
                best = tl.maximum(best, tl.max(similarities, axis=1))
            score += tl.sum(tl.where(q_rows < QUERY_TOKENS, best, 0.0))
    tl.store(score_ptr + slot, score)

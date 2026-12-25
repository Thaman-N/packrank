# PackRank

A memory-efficient late-interaction reranker that scores packed INT4 document-token embeddings directly in Triton. Document vectors stay compressed in GPU memory; query vectors are FP16 and dot products accumulate in FP32.

## Implementation

- Two 4-bit values per byte with one FP16 scale per document token: **66 bytes/token versus 256 bytes/token** for 128-dimensional FP16 vectors.
- Fused MaxSim scoring over variable-length documents. Tiles are unpacked on chip, without materializing padded floating-point candidates or full query–document similarity matrices.
- A versioned safetensors index, input validation, and an atomic packer that refuses to overwrite existing files.
- Independent FP32 PyTorch scoring for correctness checks, plus native FP16 and unquantized PyTorch baselines.

The benchmark uses BGE embeddings and CPU FAISS to select candidate documents, then reranks them with MaxSim. Document and query embeddings are precomputed; encoder inference is not part of the scoring benchmark.

## Quick start

Requires Linux, an NVIDIA GPU, Python 3.10+, and CUDA-enabled PyTorch. Tested with PyTorch 2.11.0+cu130 and Triton 3.6.0 on an RTX 5090 Laptop GPU.

Run from the repository root in a virtual environment:

```sh
python -m pip install -e ".[bench]" pytest
python -m bench.prepare_data --dataset scifact
python -m packrank.pack \
  data/scifact/colbert_corpus.safetensors \
  data/scifact/colbert_corpus.int4.safetensors
python -m bench.eval_beir --dataset scifact --stage2 int4 \
  --packed-index data/scifact/colbert_corpus.int4.safetensors --top-k 100
```

Data preparation downloads SciFact and the BGE/GTE encoder weights, then writes embeddings under `data/scifact/`. Datasets, model weights, and generated indexes are not included in the repository.

## Results

SciFact: **300 test queries and 5,183 documents**, with identical FAISS candidates across methods. Scores are nDCG@10; K is the number of candidates reranked.

| Encoder / storage | Document-vector payload (MB) | K=32 | K=100 | K=512 |
| --- | ---: | ---: | ---: | ---: |
| No reranker | — | 0.7200 | 0.7200 | 0.7200 |
| GTE-ModernColBERT / FP16 | 305.1 | 0.7483 | 0.7505 | 0.7622 |
| GTE-ModernColBERT / INT4 | 78.6 | 0.7378 | 0.7292 | 0.7313 |
| Jina Embeddings v4 / FP16 | 423.1 | 0.7595 | 0.7634 | 0.7708 |
| Jina Embeddings v4 / INT4 | 109.1 | **0.7623** | **0.7656** | **0.7722** |

FP16 denotes stored vectors; unquantized PyTorch and native scoring produce identical nDCG. Payload uses decimal MB, includes INT4 scales, and excludes document offsets, encoder weights, and working memory.

- **Storage:** INT4 reduces each encoder's document-vector payload by **74.2% (3.88× smaller)**. Jina INT4 uses **64.24% less storage than GTE FP16**, with higher observed nDCG in this experiment.
- **Quality:** GTE loses accuracy under INT4; Jina shows no aggregate degradation in this run. Jina's small INT4-over-FP16 increase and its improvement over GTE are not statistically established: paired 95% confidence intervals include zero. Tokenization and truncation also differ between encoders.
- **Scoring memory:** a repeated-corpus capacity test measured **15.95 GiB → 4.11 GiB** peak VRAM versus the native FP16 baseline. This measures capacity, not additional retrieval data or a speedup.

Jina results use its 128-dimensional multi-vector output. Its checkpoint is restricted to noncommercial research/evaluation. No end-to-end serving-memory or latency advantage is claimed.

Full methodology, confidence intervals, and raw metrics: [encoder comparison](bench/results/encoder-comparison.md) and [INT4 evaluation](bench/results/int4-evaluation.md).

## Evaluation and tests

```sh
python -m bench.evaluate_int4 \
  --packed-index data/scifact/colbert_corpus.int4.safetensors
python -m bench.bench_gpu --method int4 \
  --packed-index data/scifact/colbert_corpus.int4.safetensors \
  --output bench/results/memory-local.json
python -m pytest -q
```

The 71-test suite covers packing, malformed indexes, ragged and empty inputs, tile boundaries, numerical parity, and end-to-end evaluation. Full-dataset INT4 scores also match the independently dequantized PyTorch oracle within 7.7e-6 across the evaluated configurations.

## Attribution

The native FP16 baseline uses [Flash-MaxSim](https://github.com/roipony/flash-maxsim); the packed kernel adapts its MaxSim computation. Source revision and attribution are recorded in `packrank/kernel.py`. The upstream Apache-2.0 license is included in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

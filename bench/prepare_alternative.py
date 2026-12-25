"""Encode cached SciFact text with pinned alternative multi-vector models."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from safetensors.torch import load_file, save_file
import torch

MODELS = {
    'perplexity': ('perplexity-ai/pplx-embed-v1-late-0.6b', '4d28cf627d225552cfc29fb7df6cb0705ea0f1b3'),
    'jina': ('jinaai/jina-embeddings-v4', '853c867b65b749f3c3c72a06868140d842e04f06'),
}


def select_texts(rows, ids: list[str], is_corpus: bool) -> list[str]:
    by_id = {str(row['_id']): (f"{row.get('title', '')} {row['text']}".strip()
                              if is_corpus else row['text']) for row in rows}
    missing = set(ids) - by_id.keys()
    if missing:
        raise ValueError(f'Source text missing IDs: {sorted(missing)[:5]}')
    return [by_id[i] for i in ids]


def save_embeddings(path: Path, vectors: list[torch.Tensor]) -> dict:
    if path.exists():
        raise FileExistsError(path)
    converted = []
    ranges = []
    cursor = 0
    for vector in vectors:
        t = torch.as_tensor(vector).detach().to(device='cpu', dtype=torch.float16).contiguous()
        if t.ndim != 2 or t.shape[1] != 128 or not torch.isfinite(t).all():
            raise ValueError('Expected finite token embeddings [tokens,128]')
        converted.append(t)
        ranges.append((cursor, len(t)))
        cursor += len(t)
    if not converted:
        raise ValueError('No sequences to save')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        save_file({'embeddings': torch.cat(converted), 'index': torch.tensor(ranges, dtype=torch.int64)}, str(temporary))
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    lengths = [len(t) for t in converted]
    return {'sequences': len(lengths), 'tokens': cursor, 'min_tokens': min(lengths),
            'median_tokens': float(np.median(lengths)), 'max_tokens': max(lengths),
            'embedding_bytes': cursor * 256}


def encode_cached(texts: list[str], encode, cache_dir: Path) -> list[torch.Tensor]:
    vectors = []
    for start in range(0, len(texts), 64):
        path = cache_dir / f'{start:06}.safetensors'
        batch = texts[start:start + 64]
        if path.exists():
            data = load_file(str(path))
            output = [data['embeddings'][offset:offset + length] for offset, length in data['index'].tolist()]
        else:
            output = [torch.as_tensor(t).detach().cpu().half() for t in encode(batch)]
            if len(output) != len(batch):
                raise ValueError('Encoder returned an incorrect number of sequences')
            save_embeddings(path, output)
        if len(output) != len(batch):
            raise ValueError('Cached chunk has an incorrect number of sequences')
        vectors.extend(output)
        print(f'{cache_dir.name}: {min(start + 64, len(texts))}/{len(texts)}', flush=True)
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data/scifact'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--document-length', type=int, default=512)
    args = parser.parse_args()
    if args.batch_size < 1 or args.document_length < 1:
        parser.error('batch-size and document-length must be positive')
    if any((args.output_dir / name).exists() for name in ('colbert_corpus.safetensors', 'colbert_queries.safetensors')) and not (args.output_dir / 'encoder.json').exists():
        parser.error('Output contains embeddings without provenance; choose a new directory')
    meta = json.loads((args.data_dir / 'meta.json').read_text())
    # Read the exact original cached data; no dataset download/version refresh.
    import pyarrow as pa
    import pyarrow.ipc as ipc
    cache = Path.home() / '.cache/huggingface/datasets/BeIR___scifact'
    texts = {}
    for subset, ids, corpus in [('corpus', meta['doc_ids'], True), ('queries', meta['query_ids'], False)]:
        files = list((cache / subset).rglob(f'scifact-{subset}.arrow'))
        if len(files) != 1:
            raise ValueError(f'Expected one cached SciFact {subset} arrow file, found {len(files)}')
        with pa.memory_map(str(files[0]), 'r') as source:
            rows = ipc.open_stream(source).read_all().to_pylist()
        texts[subset] = select_texts(rows, ids, is_corpus=corpus)
    model_id, revision = MODELS[args.model]
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download(model_id, revision=revision, local_files_only=True)
    import transformers
    provenance = {'model': model_id, 'revision': revision, 'snapshot': snapshot,
                  'torch': str(torch.__version__), 'transformers': transformers.__version__,
                  'model_dtype': 'bfloat16', 'stored_embeddings_dtype': 'float16',
                  'dimension': 128, 'document_length_cap': args.document_length,
                  'batch_size': args.batch_size, 'attention': 'sdpa',
                  'source_meta_sha256': hashlib.sha256((args.data_dir / 'meta.json').read_bytes()).hexdigest(),
                  'text_order': 'exact baseline meta.json doc_ids/query_ids',
                  'scope': 'text-only, late interaction; no images or pooled embeddings'}
    if args.model == 'perplexity':
        from pylate import models
        model = models.ColBERT(model_name_or_path=snapshot, trust_remote_code=True,
                              local_files_only=True, document_length=args.document_length, device='cuda',
                              model_kwargs={'torch_dtype': torch.bfloat16, 'attn_implementation': 'sdpa'})
        provenance.update(query_length=model.query_length, query_prefix=model.query_prefix,
                          document_prefix=model.document_prefix, scorer='sum-MaxSim')
    else:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(snapshot, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                          attn_implementation='sdpa').to('cuda').eval()
        provenance.update(query_length_cap=args.document_length, query_prefix='Query: ',
                          document_prefix='Passage: ', task='retrieval',
                          scorer='sum-MaxSim; mean variant differs only by a per-query constant',
                          license='Qwen Research License: noncommercial research/evaluation only')
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / 'encoder.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if any(previous.get(k) != v for k, v in provenance.items()):
            raise ValueError('Existing artifact provenance differs; choose a new output directory')
        provenance = previous
    else:
        manifest.write_text(json.dumps(provenance, indent=2) + '\n')
    torch.cuda.reset_peak_memory_stats()
    for subset, is_query in [('queries', True), ('corpus', False)]:
        destination = args.output_dir / f'colbert_{subset}.safetensors'
        if destination.exists():
            print(f'Reusing completed {destination}', flush=True)
            continue

        def encode(batch):
            with torch.inference_mode():
                if args.model == 'perplexity':
                    return model.encode(batch, is_query=is_query, batch_size=args.batch_size,
                                        convert_to_tensor=True, show_progress_bar=False)
                return model.encode_text(batch, task='retrieval',
                                         prompt_name='query' if is_query else 'passage',
                                         return_multivector=True, batch_size=args.batch_size,
                                         max_length=args.document_length)

        vectors = encode_cached(texts[subset], encode, args.output_dir / '.chunks' / subset)
        provenance[subset] = save_embeddings(destination, vectors)
        del vectors
        manifest.write_text(json.dumps(provenance, indent=2) + '\n')
    provenance['encoding_peak_allocated_bytes'] = max(provenance.get('encoding_peak_allocated_bytes', 0),
                                                      torch.cuda.max_memory_allocated())
    (args.output_dir / 'encoder.json').write_text(json.dumps(provenance, indent=2) + '\n')
    for name in ('meta.json', 'stage1_corpus.npy', 'stage1_queries.npy'):
        link = args.output_dir / name
        target = (args.data_dir / name).resolve()
        if not link.is_symlink() or link.resolve() != target:
            link.symlink_to(target)
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == '__main__':
    main()

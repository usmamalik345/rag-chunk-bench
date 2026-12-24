# rag-chunk-bench

Zero-dependency Python 3 CLI that benchmarks RAG chunking strategies (`fixed`, `sentence`, `recursive`, and Markdown `heading`-aware) with local `BM25` and `TF-IDF` retrieval.

Measures what actually breaks production RAG pipelines:
- **Span Integrity (%):** how often the exact ground-truth answer span survives intact inside one chunk instead of being cut in half.
- **Recall@1 / Recall@3 / Recall@5** and **MRR@5** on 40 ground-truth QA queries across 10 technical Markdown docs.
- **Heading-Dependent Recall@1:** accuracy on queries where the section heading names the plan/component and the body says "this tier" or omits the subject.
- **Index & Query Latency (p50 / p99 ms)** with zero external packages or paid APIs.

## Quick start

```bash
python3 -m unittest -v test_bench.py
python3 rag_chunk_bench.py --retriever all --runs 10
```

Output JSON instead of Markdown:

```bash
python3 rag_chunk_bench.py --retriever bm25 --runs 5 --json
```

Run on your own Markdown corpus:

```bash
python3 rag_chunk_bench.py --corpus-dir ./docs --queries ./queries.json --retriever all
```

Each entry in `queries.json` needs `id`, `query`, `doc_id` (matching the `.md` filename stem), and `answer_span` (exact substring in that doc).

## Real benchmark results (Python 3.13.5, Linux, 10 runs)

Full table in [RESULTS.md](./RESULTS.md). Highlights on the bundled 10-doc / 40-query technical corpus (BM25):

| Strategy | Chunks | Avg Chars | Span Integrity | Recall@1 | Recall@3 | MRR@5 | Heading-Dep R@1 | Query p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed-300` | 40 | 263.9 | 92.5% | 80.0% | 92.5% | 0.8583 | 50.0% | 0.028 ms |
| `fixed-300-ov60` | 48 | 267.3 | 97.5% | 77.5% | 97.5% | 0.8750 | 57.1% | 0.033 ms |
| `fixed-600` | 21 | 503.0 | 100.0% | 87.5% | 100.0% | 0.9375 | 85.7% | 0.016 ms |
| `fixed-600-ov120` | 23 | 527.0 | 100.0% | 95.0% | 100.0% | 0.9750 | 92.9% | 0.018 ms |
| `sentence-500` | 29 | 392.1 | 100.0% | 95.0% | 100.0% | 0.9750 | 92.9% | 0.021 ms |
| `recursive-500` | 32 | 384.4 | 100.0% | **97.5%** | **100.0%** | **0.9875** | **92.9%** | 0.023 ms |
| `heading-600` | 49 | 241.0 | 100.0% | 92.5% | 97.5% | 0.9550 | 92.9% | 0.032 ms |

### Key takeaways from the numbers

1. **Small fixed chunks (`fixed-300`) silently lose answers:** 7.5% of answer spans are split across chunk boundaries (92.5% span integrity), and heading-dependent Recall@1 drops to **50.0%**.
2. **Overlap on small fixed chunks helps Recall@3 but hurts Recall@1:** `fixed-300-ov60` lifts Recall@3 from 92.5% to 97.5%, yet Recall@1 falls from 80.0% to 77.5% (BM25) and 77.5% to 75.0% (TF-IDF) because overlapping neighbor chunks compete for rank 1.
3. **`recursive-500` wins overall accuracy:** 97.5% Recall@1, 100% Recall@3, and 0.9875 MRR@5 on both BM25 and TF-IDF with 100% span integrity.
4. **`heading-600` cuts chunk size by 37% (241 vs 384 chars):** prepending `[Doc Title > Section Heading]` preserves 100% span integrity and 92.9% heading-dependent Recall@1 while sending fewer prompt tokens to the LLM.
5. **BM25 runs ~25% faster than TF-IDF** on both indexing (0.65–0.88 ms vs 0.83–1.11 ms) and query p50 (0.016–0.033 ms vs 0.022–0.042 ms).

## License

MIT — see [LICENSE](./LICENSE).

## Author

Built by [Osama Malik](https://osamamalik.me), AI Agent Engineer in Islamabad, Pakistan. Full benchmark write-up at [osamamalik.me/blog/rag-chunking-strategy-benchmark.html](https://osamamalik.me/blog/rag-chunking-strategy-benchmark.html).

#!/usr/bin/env python3
"""rag-chunk-bench: Zero-dependency Python CLI benchmark for RAG chunking & retrieval.

Compares fixed-size, sentence-aware, recursive, and Markdown heading-aware chunking
with BM25 and TF-IDF retrieval on Recall@k, MRR@5, answer-span integrity, and latency.

Author: Osama Malik, AI Agent Engineer in Islamabad, Pakistan (https://osamamalik.me)
License: MIT
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable

from corpus import DOCUMENTS, QUERIES

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9#])")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def chunk_fixed(doc: dict[str, str], size: int, overlap: int) -> list[Chunk]:
    text = doc["text"].strip()
    step = max(1, size - overlap)
    chunks: list[Chunk] = []
    idx = 0
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(Chunk(f"{doc['id']}#f{idx}", doc["id"], piece))
            idx += 1
        if start + size >= len(text):
            break
    return chunks


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        if para.startswith("#"):
            sentences.append(para)
        else:
            parts = SENTENCE_SPLIT_RE.split(para.replace("\n", " "))
            sentences.extend(p.strip() for p in parts if p.strip())
    return sentences


def chunk_sentence(doc: dict[str, str], target_chars: int = 500, overlap_sentences: int = 1) -> list[Chunk]:
    sents = _split_sentences(doc["text"])
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_len = 0
    idx = 0
    for s in sents:
        add_len = len(s) + (1 if buf else 0)
        if buf and buf_len + add_len > target_chars:
            chunks.append(Chunk(f"{doc['id']}#s{idx}", doc["id"], " ".join(buf)))
            idx += 1
            buf = buf[-overlap_sentences:] if overlap_sentences > 0 else []
            buf_len = sum(len(x) for x in buf) + max(0, len(buf) - 1)
        buf.append(s)
        buf_len += len(s) + (1 if len(buf) > 1 else 0)
    if buf:
        chunks.append(Chunk(f"{doc['id']}#s{idx}", doc["id"], " ".join(buf)))
    return chunks


def chunk_recursive(doc: dict[str, str], target_chars: int = 500, overlap: int = 80) -> list[Chunk]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc["text"].strip()) if p.strip()]
    units: list[str] = []
    for p in paragraphs:
        if len(p) <= target_chars:
            units.append(p)
        else:
            for s in _split_sentences(p):
                if len(s) <= target_chars:
                    units.append(s)
                else:
                    for i in range(0, len(s), target_chars):
                        units.append(s[i : i + target_chars])

    chunks: list[Chunk] = []
    cur = ""
    idx = 0
    for u in units:
        candidate = f"{cur}\n\n{u}".strip() if cur else u
        if cur and len(candidate) > target_chars:
            chunks.append(Chunk(f"{doc['id']}#r{idx}", doc["id"], cur))
            idx += 1
            tail = cur[-overlap:].strip() if overlap > 0 else ""
            cur = f"{tail}\n{u}".strip() if tail else u
        else:
            cur = candidate
    if cur:
        chunks.append(Chunk(f"{doc['id']}#r{idx}", doc["id"], cur))
    return chunks


def chunk_heading(doc: dict[str, str], target_chars: int = 600) -> list[Chunk]:
    lines = doc["text"].strip().splitlines()
    h1 = doc.get("title", doc["id"])
    h2 = ""
    sections: list[tuple[str, str]] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            prefix = f"{h1} > {h2}" if h2 else h1
            sections.append((prefix, body))
        buf.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            flush()
            h1 = stripped[2:].strip()
            h2 = ""
        elif stripped.startswith("## "):
            flush()
            h2 = stripped[3:].strip()
        elif stripped.startswith("### "):
            flush()
            h2 = stripped[4:].strip()
        else:
            buf.append(line)
    flush()

    chunks: list[Chunk] = []
    idx = 0
    for prefix, body in sections:
        header = f"[{prefix}]\n"
        if len(header) + len(body) <= target_chars:
            chunks.append(Chunk(f"{doc['id']}#h{idx}", doc["id"], header + body))
            idx += 1
        else:
            sents = _split_sentences(body)
            cur: list[str] = []
            for s in sents:
                joined = " ".join(cur + [s])
                if cur and len(header) + len(joined) > target_chars:
                    chunks.append(Chunk(f"{doc['id']}#h{idx}", doc["id"], header + " ".join(cur)))
                    idx += 1
                    cur = [cur[-1], s]
                else:
                    cur.append(s)
            if cur:
                chunks.append(Chunk(f"{doc['id']}#h{idx}", doc["id"], header + " ".join(cur)))
                idx += 1
    return chunks


STRATEGIES: dict[str, Callable[[dict[str, str]], list[Chunk]]] = {
    "fixed-300": lambda d: chunk_fixed(d, 300, 0),
    "fixed-300-ov60": lambda d: chunk_fixed(d, 300, 60),
    "fixed-600": lambda d: chunk_fixed(d, 600, 0),
    "fixed-600-ov120": lambda d: chunk_fixed(d, 600, 120),
    "sentence-500": lambda d: chunk_sentence(d, 500, 1),
    "recursive-500": lambda d: chunk_recursive(d, 500, 80),
    "heading-600": lambda d: chunk_heading(d, 600),
}


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_freqs: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        for c in chunks:
            toks = tokenize(c.text)
            tf = Counter(toks)
            self.term_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for t in tf:
                self.doc_freqs[t] += 1
        self.n = len(chunks)
        self.avgdl = (sum(self.doc_lens) / self.n) if self.n else 1.0
        self.idf = {
            t: math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for t, df in self.doc_freqs.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[Chunk]:
        q_toks = tokenize(query)
        scores: list[tuple[float, int]] = []
        for i in range(self.n):
            tf_map = self.term_freqs[i]
            dl = self.doc_lens[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            score = 0.0
            for t in q_toks:
                tf = tf_map.get(t, 0)
                if tf:
                    score += self.idf.get(t, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            if score > 0.0:
                scores.append((score, i))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [self.chunks[i] for _, i in scores[:top_k]]


class TFIDFIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.n = len(chunks)
        df: Counter[str] = Counter()
        tfs: list[Counter[str]] = []
        for c in chunks:
            tf = Counter(tokenize(c.text))
            tfs.append(tf)
            for t in tf:
                df[t] += 1
        self.idf = {t: math.log((1.0 + self.n) / (1.0 + count)) + 1.0 for t, count in df.items()}
        self.vecs: list[dict[str, float]] = []
        self.norms: list[float] = []
        for tf in tfs:
            vec = {t: (1.0 + math.log(cnt)) * self.idf[t] for t, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vecs.append(vec)
            self.norms.append(norm)

    def search(self, query: str, top_k: int = 5) -> list[Chunk]:
        q_tf = Counter(tokenize(query))
        q_vec = {t: (1.0 + math.log(cnt)) * self.idf[t] for t, cnt in q_tf.items() if t in self.idf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scores: list[tuple[float, int]] = []
        for i in range(self.n):
            vec = self.vecs[i]
            dot = sum(val * vec.get(t, 0.0) for t, val in q_vec.items())
            if dot > 0.0:
                scores.append((dot / (self.norms[i] * q_norm), i))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [self.chunks[i] for _, i in scores[:top_k]]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def load_custom_corpus(corpus_dir: pathlib.Path, queries_path: pathlib.Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    docs: list[dict[str, str]] = []
    for path in sorted(corpus_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        first_h1 = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), path.stem)
        docs.append({"id": path.stem, "title": first_h1, "text": text})
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    return docs, queries


def evaluate(
    docs: list[dict[str, str]],
    queries: list[dict[str, str]],
    retriever_name: str,
    runs: int = 5,
) -> list[dict[str, object]]:
    index_cls = BM25Index if retriever_name == "bm25" else TFIDFIndex
    results: list[dict[str, object]] = []

    for strat_name, chunk_fn in STRATEGIES.items():
        index_times_ms: list[float] = []
        chunks: list[Chunk] = []
        index = None
        for _ in range(runs):
            t0 = time.perf_counter()
            chunks = []
            for d in docs:
                chunks.extend(chunk_fn(d))
            index = index_cls(chunks)
            index_times_ms.append((time.perf_counter() - t0) * 1000.0)

        assert index is not None
        by_doc: dict[str, list[Chunk]] = {}
        for c in chunks:
            by_doc.setdefault(c.doc_id, []).append(c)

        intact = 0
        r1 = r3 = r5 = 0
        mrr5 = 0.0
        hd_r1 = hd_total = 0
        query_latencies_ms: list[float] = []

        for run_idx in range(runs):
            for q in queries:
                span = q["answer_span"].lower()
                doc_id = q["doc_id"]
                t0 = time.perf_counter()
                hits = index.search(q["query"], top_k=5)
                query_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                if run_idx == 0:
                    if any(span in c.text.lower() for c in by_doc.get(doc_id, [])):
                        intact += 1
                    rank = 0
                    for pos, c in enumerate(hits, start=1):
                        if c.doc_id == doc_id and span in c.text.lower():
                            rank = pos
                            break
                    if rank == 1:
                        r1 += 1
                    if 0 < rank <= 3:
                        r3 += 1
                    if 0 < rank <= 5:
                        r5 += 1
                        mrr5 += 1.0 / rank
                    if q.get("category") == "heading_dependent":
                        hd_total += 1
                        if rank == 1:
                            hd_r1 += 1

        total_q = len(queries)
        results.append(
            {
                "retriever": retriever_name,
                "strategy": strat_name,
                "chunks": len(chunks),
                "avg_chars": round(sum(len(c.text) for c in chunks) / max(1, len(chunks)), 1),
                "span_integrity_pct": round(100.0 * intact / total_q, 1),
                "recall_at_1_pct": round(100.0 * r1 / total_q, 1),
                "recall_at_3_pct": round(100.0 * r3 / total_q, 1),
                "recall_at_5_pct": round(100.0 * r5 / total_q, 1),
                "mrr_at_5": round(mrr5 / total_q, 4),
                "heading_dep_r1_pct": round(100.0 * hd_r1 / max(1, hd_total), 1),
                "index_p50_ms": round(statistics.median(index_times_ms), 3),
                "query_p50_ms": round(percentile(query_latencies_ms, 50), 3),
                "query_p95_ms": round(percentile(query_latencies_ms, 95), 3),
                "query_p99_ms": round(percentile(query_latencies_ms, 99), 3),
            }
        )
    return results


def format_markdown(rows: list[dict[str, object]]) -> str:
    header = (
        "| Retriever | Strategy | Chunks | Avg Chars | Span Integrity | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Heading-Dep R@1 | Index p50 (ms) | Query p50 (ms) | Query p99 (ms) |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['retriever']} | {r['strategy']} | {r['chunks']} | {r['avg_chars']} | "
            f"{r['span_integrity_pct']}% | {r['recall_at_1_pct']}% | {r['recall_at_3_pct']}% | "
            f"{r['recall_at_5_pct']}% | {r['mrr_at_5']:.4f} | {r['heading_dep_r1_pct']}% | "
            f"{r['index_p50_ms']:.3f} | {r['query_p50_ms']:.3f} | {r['query_p99_ms']:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RAG chunking strategies with BM25 and TF-IDF.")
    parser.add_argument("--retriever", choices=["bm25", "tfidf", "all"], default="all")
    parser.add_argument("--runs", type=int, default=5, help="Timing iterations per strategy (default: 5)")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")
    parser.add_argument("--corpus-dir", type=pathlib.Path, help="Optional directory of .md files")
    parser.add_argument("--queries", type=pathlib.Path, help="Optional JSON file of ground-truth queries")
    args = parser.parse_args()

    if args.corpus_dir or args.queries:
        if not (args.corpus_dir and args.queries):
            parser.error("--corpus-dir and --queries must be passed together")
        docs, queries = load_custom_corpus(args.corpus_dir, args.queries)
    else:
        docs, queries = DOCUMENTS, QUERIES

    retrievers = ["bm25", "tfidf"] if args.retriever == "all" else [args.retriever]
    rows: list[dict[str, object]] = []
    for ret in retrievers:
        rows.extend(evaluate(docs, queries, ret, runs=max(1, args.runs)))

    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(format_markdown(rows))


if __name__ == "__main__":
    main()

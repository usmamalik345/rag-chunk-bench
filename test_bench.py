"""Unit tests for rag-chunk-bench."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from corpus import DOCUMENTS, QUERIES
from rag_chunk_bench import (
    BM25Index,
    STRATEGIES,
    TFIDFIndex,
    chunk_heading,
    evaluate,
    load_custom_corpus,
)


class TestRagChunkBench(unittest.TestCase):
    def test_corpus_ground_truth_spans_exist_in_source_docs(self) -> None:
        by_id = {d["id"]: d["text"].lower() for d in DOCUMENTS}
        self.assertEqual(len(DOCUMENTS), 10)
        self.assertEqual(len(QUERIES), 40)
        for q in QUERIES:
            self.assertIn(q["doc_id"], by_id)
            self.assertIn(q["answer_span"].lower(), by_id[q["doc_id"]], msg=f"Missing span for {q['id']}")

    def test_all_chunkers_produce_non_empty_chunks(self) -> None:
        doc = DOCUMENTS[0]
        for name, fn in STRATEGIES.items():
            chunks = fn(doc)
            self.assertGreater(len(chunks), 0, msg=f"{name} produced no chunks")
            for c in chunks:
                self.assertEqual(c.doc_id, doc["id"])
                self.assertTrue(c.text.strip())

    def test_heading_chunker_prepends_section_context(self) -> None:
        chunks = chunk_heading(DOCUMENTS[0], target_chars=600)
        self.assertTrue(any("Starter Plan Limits" in c.text and "60 requests per minute" in c.text for c in chunks))
        self.assertTrue(any("Enterprise Plan Limits" in c.text and "50,000,000 tokens" in c.text for c in chunks))

    def test_retrievers_rank_relevant_chunk_first(self) -> None:
        chunks = [c for d in DOCUMENTS for c in chunk_heading(d, target_chars=600)]
        for cls in (BM25Index, TFIDFIndex):
            idx = cls(chunks)
            hits = idx.search("Enterprise plan daily token ingestion limit", top_k=3)
            self.assertGreater(len(hits), 0)
            self.assertIn("50,000,000 tokens", hits[0].text)

    def test_custom_corpus_loader_and_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "sample.md").write_text("# Demo\n\n## Limits\n\nMax upload is 42 MB.\n", encoding="utf-8")
            q_path = p / "queries.json"
            q_path.write_text(
                json.dumps([{"id": "q1", "query": "Max upload limit", "doc_id": "sample", "answer_span": "42 MB", "category": "fact"}]),
                encoding="utf-8",
            )
            docs, queries = load_custom_corpus(p, q_path)
            rows = evaluate(docs, queries, "bm25", runs=1)
            self.assertEqual(len(rows), len(STRATEGIES))

        proc = subprocess.run(
            [sys.executable, str(Path(__file__).parent / "rag_chunk_bench.py"), "--retriever", "bm25", "--runs", "1", "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertEqual(len(parsed), len(STRATEGIES))
        self.assertIn("mrr_at_5", parsed[0])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.io_utils import validate_corpus
from src.preprocessing import normalize_dense_text, tokenize
from src.retrieval import reciprocal_rank_fusion, top_indices
from src.trec import RunEntry, read_queries, read_run, write_run
from eval.evaluate import average_precision, ndcg_at_k, precision_at_k, recall_at_k


class PreprocessingTests(unittest.TestCase):
    def test_tokenize_normalizes_and_removes_common_words(self):
        tokens = tokenize("The Educational Games, for Early-Literacy!")
        self.assertIn("educational", tokens)
        self.assertIn("games", tokens)
        self.assertIn("early-literacy", tokens)
        self.assertNotIn("the", tokens)

    def test_dense_normalization(self):
        self.assertEqual(normalize_dense_text("a\n  b\t c"), "a b c")


class RetrievalTests(unittest.TestCase):
    def test_top_indices_are_descending(self):
        scores = np.array([0.1, 0.9, 0.5, 0.2])
        self.assertEqual(top_indices(scores, 3).tolist(), [1, 2, 3])

    def test_rrf_rewards_shared_high_rank(self):
        first = [("a", 10.0), ("b", 9.0), ("c", 8.0)]
        second = [("b", 1.0), ("d", 0.9), ("a", 0.8)]
        fused = reciprocal_rank_fusion([first, second], rrf_k=60, top_k=4)
        self.assertEqual(fused[0][0], "b")
        self.assertEqual({doc_id for doc_id, _ in fused}, {"a", "b", "c", "d"})


class FormatTests(unittest.TestCase):
    def test_run_round_trip(self):
        entries = [
            RunEntry("q1", "d1", 1, 2.0, "test"),
            RunEntry("q1", "d2", 2, 1.0, "test"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.trec"
            write_run(path, entries)
            loaded = read_run(path)
        self.assertEqual([entry.doc_id for entry in loaded["q1"]], ["d1", "d2"])

    def test_queries_require_unique_qids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queries.tsv"
            path.write_text("q1\tfirst\nq1\tsecond\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_queries(path)

    def test_corpus_rejects_duplicate_ids(self):
        base = {
            "id": "1", "title": "Title", "abstract": "Abstract",
            "authors": [], "categories": [], "date": "2026-01-01",
        }
        with self.assertRaises(ValueError):
            validate_corpus([base, dict(base)])


class MetricTests(unittest.TestCase):
    def test_ir_metrics(self):
        ranked = ["d1", "d2", "d3", "d4"]
        judged = {"d1": 2, "d2": 0, "d3": 1, "d5": 1}
        self.assertAlmostEqual(precision_at_k(ranked, judged, 4), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, judged, 4), 2 / 3)
        self.assertAlmostEqual(average_precision(ranked, judged), (1.0 + 2 / 3) / 3)
        self.assertGreater(ndcg_at_k(ranked, judged, 4), 0.0)
        self.assertLessEqual(ndcg_at_k(ranked, judged, 4), 1.0)


if __name__ == "__main__":
    unittest.main()

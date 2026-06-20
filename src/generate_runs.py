from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, load_config
from .io_utils import load_corpus
from .retrieval import BM25Retriever, DenseRetriever, load_index_manifest, reciprocal_rank_fusion
from .trec import RunEntry, read_queries, write_run


def _entries(qid: str, ranking: list[tuple[str, float]], system: str) -> list[RunEntry]:
    return [
        RunEntry(qid=qid, doc_id=doc_id, rank=rank, score=score, system=system)
        for rank, (doc_id, score) in enumerate(ranking, 1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera runs BM25, denso e hibrido no formato TREC.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("eval/queries.tsv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    retrieval = config["retrieval"]
    top_k = args.top_k or int(retrieval["run_top_k"])
    documents = load_corpus(args.corpus)
    queries = read_queries(args.queries)
    manifest = load_index_manifest(args.artifacts / "index_manifest.json")
    if int(manifest["corpus_size"]) != len(documents):
        raise ValueError("Indices foram gerados para outro corpus; reconstrua com build_indices")
    embeddings = np.load(args.artifacts / "dense_embeddings.npy")

    bm25 = BM25Retriever(documents, k1=float(retrieval["bm25_k1"]), b=float(retrieval["bm25_b"]))
    dense = DenseRetriever(documents, embeddings, manifest["dense_model"])
    bm25_entries: list[RunEntry] = []
    dense_entries: list[RunEntry] = []
    hybrid_entries: list[RunEntry] = []

    for qid, query in queries:
        print(f"Processando {qid}: {query}")
        bm25_ranking = bm25.search(query, top_k)
        dense_ranking = dense.search(query, top_k)
        hybrid_ranking = reciprocal_rank_fusion(
            [bm25_ranking, dense_ranking],
            rrf_k=int(retrieval["rrf_k"]),
            top_k=top_k,
        )
        bm25_entries.extend(_entries(qid, bm25_ranking, "bm25"))
        dense_entries.extend(_entries(qid, dense_ranking, "dense_minilm"))
        hybrid_entries.extend(_entries(qid, hybrid_ranking, "hybrid_rrf"))

    write_run(args.runs / "bm25.trec", bm25_entries)
    write_run(args.runs / "dense.trec", dense_entries)
    write_run(args.runs / "hybrid_rrf.trec", hybrid_entries)
    print(f"Runs salvos em {args.runs}")


if __name__ == "__main__":
    main()


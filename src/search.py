from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, load_config
from .io_utils import load_corpus
from .retrieval import BM25Retriever, DenseRetriever, load_index_manifest, reciprocal_rank_fusion


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstração de busca de artigos cientificos.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--system", choices=("bm25", "dense", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    config = load_config(args.config)["retrieval"]
    documents = load_corpus(args.corpus)
    by_id = {document["id"]: document for document in documents}
    manifest = load_index_manifest(args.artifacts / "index_manifest.json")
    embeddings = np.load(args.artifacts / "dense_embeddings.npy")
    bm25 = BM25Retriever(documents, float(config["bm25_k1"]), float(config["bm25_b"]))
    dense = DenseRetriever(documents, embeddings, manifest["dense_model"])

    if args.system == "bm25":
        ranking = bm25.search(args.query, args.top_k)
    elif args.system == "dense":
        ranking = dense.search(args.query, args.top_k)
    else:
        depth = max(args.top_k, 100)
        ranking = reciprocal_rank_fusion(
            [bm25.search(args.query, depth), dense.search(args.query, depth)],
            int(config["rrf_k"]),
            args.top_k,
        )

    print(f"\nConsulta: {args.query}")
    print(f"Sistema: {args.system}\n")
    for rank, (doc_id, score) in enumerate(ranking, 1):
        document = by_id[doc_id]
        print(f"{rank:>2}. [{score:.6f}] {document['title']}")
        print(f"    ID: {doc_id} | Data: {document['date']} | {document.get('url') or ''}")


if __name__ == "__main__":
    main()


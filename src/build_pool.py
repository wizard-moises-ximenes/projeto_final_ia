from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .io_utils import load_corpus
from .trec import read_queries, read_run


def clean_tsv(value: object) -> str:
    return " ".join(str(value or "").replace("\t", " ").split())


def main() -> None:
    parser = argparse.ArgumentParser(description="Monta pool top-k dos runs para anotacao manual.")
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("eval/queries.tsv"))
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        default=[Path("runs/bm25.trec"), Path("runs/dense.trec"), Path("runs/hybrid_rrf.trec")],
    )
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("eval/pool.tsv"))
    args = parser.parse_args()

    documents = {document["id"]: document for document in load_corpus(args.corpus)}
    queries = dict(read_queries(args.queries))
    pooled: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))

    for run_path in args.runs:
        run = read_run(run_path)
        for qid, entries in run.items():
            for entry in entries[: args.depth]:
                pooled[qid][entry.doc_id][entry.system] = entry.rank

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["qid", "query", "doc_id", "best_rank", "source_ranks", "title", "abstract", "date", "url", "relevance"]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for qid in queries:
            candidates = pooled.get(qid, {})
            ordered = sorted(
                candidates.items(),
                key=lambda item: (min(item[1].values()), item[0]),
            )
            for doc_id, ranks in ordered:
                if doc_id not in documents:
                    raise ValueError(f"Documento do run nao existe no corpus: {doc_id}")
                document = documents[doc_id]
                writer.writerow({
                    "qid": qid,
                    "query": clean_tsv(queries[qid]),
                    "doc_id": doc_id,
                    "best_rank": min(ranks.values()),
                    "source_ranks": ";".join(f"{system}:{rank}" for system, rank in sorted(ranks.items())),
                    "title": clean_tsv(document["title"]),
                    "abstract": clean_tsv(document["abstract"]),
                    "date": document["date"],
                    "url": document.get("url") or "",
                    "relevance": "",
                })
    total = sum(len(documents_by_qid) for documents_by_qid in pooled.values())
    print(f"Pool salvo em {args.output}: {total} pares query-documento para anotar.")


if __name__ == "__main__":
    main()


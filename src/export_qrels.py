from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Valida pool anotado e exporta qrels TREC.")
    parser.add_argument("--pool", type=Path, default=Path("eval/pool.tsv"))
    parser.add_argument("--output", type=Path, default=Path("eval/qrels.tsv"))
    args = parser.parse_args()

    rows: list[tuple[str, str, int]] = []
    relevant = defaultdict(int)
    seen: set[tuple[str, str]] = set()
    with args.pool.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"qid", "doc_id", "relevance"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Pool sem colunas obrigatorias: qid, doc_id, relevance")
        for line_number, row in enumerate(reader, 2):
            value = (row.get("relevance") or "").strip()
            if value not in {"0", "1", "2"}:
                raise ValueError(f"Relevancia ausente/invalida na linha {line_number}: {value!r}")
            key = (row["qid"], row["doc_id"])
            if key in seen:
                raise ValueError(f"Par duplicado no pool: {key}")
            seen.add(key)
            relevance = int(value)
            rows.append((row["qid"], row["doc_id"], relevance))
            if relevance > 0:
                relevant[row["qid"]] += 1

    qids = sorted({qid for qid, _, _ in rows})
    without_relevant = [qid for qid in qids if relevant[qid] == 0]
    if without_relevant:
        raise ValueError(f"Queries sem documento relevante: {', '.join(without_relevant)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for qid, doc_id, relevance in rows:
            handle.write(f"{qid}\t0\t{doc_id}\t{relevance}\n")
    print(f"Qrels salvo em {args.output}: {len(rows)} julgamentos, {len(qids)} queries.")


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path


def save_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interface interativa para anotar o pool.")
    parser.add_argument("--pool", type=Path, default=Path("eval/pool.tsv"))
    parser.add_argument("--qid", help="Anotar apenas uma query, por exemplo q1")
    parser.add_argument("--abstract-chars", type=int, default=1400)
    args = parser.parse_args()

    with args.pool.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "relevance" not in reader.fieldnames:
            raise ValueError("Pool invalido: coluna relevance ausente")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    candidates = [
        index for index, row in enumerate(rows)
        if (not args.qid or row["qid"] == args.qid) and row["relevance"].strip() not in {"0", "1", "2"}
    ]
    if args.qid and not any(row["qid"] == args.qid for row in rows):
        raise ValueError(f"QID inexistente no pool: {args.qid}")
    if not candidates:
        print("Nenhum julgamento pendente para o filtro informado.")
        return

    print("Escala: 2=diretamente relevante, 1=parcialmente relevante, 0=nao relevante")
    print("Comandos: s=pular por enquanto, q=salvar e sair\n")
    completed = sum(row["relevance"].strip() in {"0", "1", "2"} for row in rows)
    for position, index in enumerate(candidates, 1):
        row = rows[index]
        print("=" * 100)
        print(f"Pendente {position}/{len(candidates)} | Total concluido {completed}/{len(rows)}")
        print(f"QUERY [{row['qid']}]: {row['query']}")
        print(f"RANKS: {row['source_ranks']}")
        print(f"TITULO: {row['title']}")
        print(f"DATA: {row['date']} | URL: {row['url']}")
        abstract = row["abstract"]
        suffix = "..." if len(abstract) > args.abstract_chars else ""
        print(f"ABSTRACT: {abstract[:args.abstract_chars]}{suffix}\n")

        while True:
            answer = input("Relevancia [0/1/2/s/q]: ").strip().lower()
            if answer in {"0", "1", "2"}:
                row["relevance"] = answer
                completed += 1
                save_rows(args.pool, rows, fieldnames)
                break
            if answer == "s":
                break
            if answer == "q":
                save_rows(args.pool, rows, fieldnames)
                counts = Counter(item["relevance"].strip() or "pendente" for item in rows)
                print(f"Progresso salvo: {dict(counts)}")
                return
            print("Entrada invalida. Use 0, 1, 2, s ou q.")

    counts = Counter(item["relevance"].strip() or "pendente" for item in rows)
    print(f"\nAnotacao encerrada. Estado: {dict(counts)}")


if __name__ == "__main__":
    main()


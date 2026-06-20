from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"Qrels invalido em {path}:{line_number}")
            qid, _iteration, doc_id, relevance = parts
            if doc_id in qrels[qid]:
                raise ValueError(f"Julgamento duplicado para {qid}/{doc_id}")
            value = int(relevance)
            if value not in (0, 1, 2):
                raise ValueError(f"Relevancia invalida em {path}:{line_number}: {value}")
            qrels[qid][doc_id] = value
    if not qrels:
        raise ValueError(f"Qrels vazio: {path}")
    return dict(qrels)


def read_run(path: Path) -> dict[str, list[str]]:
    run: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"Run invalido em {path}:{line_number}")
            qid, q0, doc_id, rank, score, _system = parts
            if q0 != "Q0":
                raise ValueError(f"Campo Q0 invalido em {path}:{line_number}")
            int_rank = int(rank)
            float(score)
            run[qid].append((int_rank, doc_id))
    result: dict[str, list[str]] = {}
    for qid, entries in run.items():
        entries.sort()
        ranks = [rank for rank, _ in entries]
        if ranks != list(range(1, len(entries) + 1)):
            raise ValueError(f"Ranks nao sequenciais em {path}, query {qid}")
        ids = [doc_id for _, doc_id in entries]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Documentos duplicados em {path}, query {qid}")
        result[qid] = ids
    return result


def precision_at_k(ranked: list[str], judged: dict[str, int], k: int) -> float:
    return sum(judged.get(doc_id, 0) > 0 for doc_id in ranked[:k]) / k


def recall_at_k(ranked: list[str], judged: dict[str, int], k: int) -> float:
    total = sum(value > 0 for value in judged.values())
    return 0.0 if total == 0 else sum(judged.get(doc_id, 0) > 0 for doc_id in ranked[:k]) / total


def average_precision(ranked: list[str], judged: dict[str, int]) -> float:
    total = sum(value > 0 for value in judged.values())
    if total == 0:
        return 0.0
    hits = 0
    score = 0.0
    for rank, doc_id in enumerate(ranked, 1):
        if judged.get(doc_id, 0) > 0:
            hits += 1
            score += hits / rank
    return score / total


def ndcg_at_k(ranked: list[str], judged: dict[str, int], k: int) -> float:
    def dcg(values: list[int]) -> float:
        return sum(value / math.log2(index + 2) for index, value in enumerate(values))

    gains = [judged.get(doc_id, 0) for doc_id in ranked[:k]]
    ideal = sorted(judged.values(), reverse=True)[:k]
    denominator = dcg(ideal)
    return 0.0 if denominator == 0 else dcg(gains) / denominator


def evaluate(qrels: dict[str, dict[str, int]], run: dict[str, list[str]], k: int) -> list[dict]:
    missing = sorted(set(qrels) - set(run))
    extra = sorted(set(run) - set(qrels))
    if missing or extra:
        raise ValueError(f"QIDs incompatíveis; ausentes no run={missing}, sem qrels={extra}")
    rows = []
    for qid in sorted(qrels):
        ranked = run[qid]
        judged = qrels[qid]
        rows.append({
            "qid": qid,
            f"P@{k}": precision_at_k(ranked, judged, k),
            f"R@{k}": recall_at_k(ranked, judged, k),
            "AP": average_precision(ranked, judged),
            f"nDCG@{k}": ndcg_at_k(ranked, judged, k),
        })
    return rows


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Avaliacao estrita de runs TREC.")
    parser.add_argument("--qrels", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path, nargs="+")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    qrels = read_qrels(args.qrels)
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    summaries: list[dict] = []
    metric_keys = [f"P@{args.k}", f"R@{args.k}", "AP", f"nDCG@{args.k}"]

    for run_path in args.runs:
        rows = evaluate(qrels, read_run(run_path), args.k)
        system = run_path.stem
        for row in rows:
            all_rows.append({"system": system, **row})
        summary = {"system": system, **{key: mean(rows, key) for key in metric_keys}}
        summaries.append(summary)
        print(f"\n=== {system} ===")
        print(" | ".join(f"{key}={summary[key]:.4f}" for key in metric_keys))

    for filename, rows in (("metrics_by_query.csv", all_rows), ("metrics_summary.csv", summaries)):
        path = args.output / filename
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    latex_names = {"bm25": "BM25", "dense": "Denso MiniLM", "hybrid_rrf": "Hibrido RRF"}
    with (args.output / "metrics_table.tex").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\\begin{tabular}{lrrrr}\n")
        handle.write("\\toprule\n")
        handle.write("Sistema & P@10 & R@10 & MAP & nDCG@10 \\\\\n")
        handle.write("\\midrule\n")
        for summary in summaries:
            system = latex_names.get(summary["system"], summary["system"].replace("_", "\\_"))
            handle.write(
                f"{system} & {summary[f'P@{args.k}']:.4f} & {summary[f'R@{args.k}']:.4f} "
                f"& {summary['AP']:.4f} & {summary[f'nDCG@{args.k}']:.4f} \\\\\n"
            )
        handle.write("\\bottomrule\n\\end{tabular}\n")

    by_query: dict[str, dict[str, float]] = defaultdict(dict)
    ndcg_key = f"nDCG@{args.k}"
    for row in all_rows:
        by_query[row["qid"]][row["system"]] = float(row[ndcg_key])
    candidates = []
    for qid, systems in by_query.items():
        if "bm25" in systems and "dense" in systems:
            candidates.append((abs(systems["bm25"] - systems["dense"]), qid, systems))
    candidates.sort(reverse=True)
    with (args.output / "qualitative_candidates.txt").open("w", encoding="utf-8") as handle:
        handle.write("Queries sugeridas para analise qualitativa (maior diferenca BM25 x denso):\n")
        for gap, qid, systems in candidates[:2]:
            handle.write(f"{qid}: diferenca={gap:.4f}; {systems}\n")
    print(f"\nResultados salvos em {args.output}")


if __name__ == "__main__":
    main()

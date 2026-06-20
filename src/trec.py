from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class RunEntry:
    qid: str
    doc_id: str
    rank: int
    score: float
    system: str


def write_run(path: str | Path, entries: Iterable[RunEntry]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            handle.write(
                f"{entry.qid} Q0 {entry.doc_id} {entry.rank} "
                f"{entry.score:.8f} {entry.system}\n"
            )


def read_run(path: str | Path, strict: bool = True) -> dict[str, list[RunEntry]]:
    source = Path(path)
    grouped: dict[str, list[RunEntry]] = defaultdict(list)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"Run invalido em {source}:{line_number}; esperado 6 campos")
            qid, q0, doc_id, rank, score, system = parts
            if q0 != "Q0":
                raise ValueError(f"Run invalido em {source}:{line_number}; segundo campo deve ser Q0")
            grouped[qid].append(RunEntry(qid, doc_id, int(rank), float(score), system))

    for qid, entries in grouped.items():
        entries.sort(key=lambda item: item.rank)
        if strict:
            expected = list(range(1, len(entries) + 1))
            ranks = [entry.rank for entry in entries]
            if ranks != expected:
                raise ValueError(f"Ranks nao sequenciais em {source}, query {qid}")
            ids = [entry.doc_id for entry in entries]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Documentos duplicados em {source}, query {qid}")
    return dict(grouped)


def read_queries(path: str | Path) -> list[tuple[str, str]]:
    source = Path(path)
    queries: list[tuple[str, str]] = []
    seen: set[str] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) != 2 or not all(part.strip() for part in parts):
                raise ValueError(f"Query invalida em {source}:{line_number}")
            qid, text = (part.strip() for part in parts)
            if qid in seen:
                raise ValueError(f"QID duplicado: {qid}")
            seen.add(qid)
            queries.append((qid, text))
    if not queries:
        raise ValueError(f"Nenhuma query encontrada em {source}")
    return queries


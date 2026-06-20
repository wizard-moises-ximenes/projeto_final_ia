from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator


REQUIRED_CORPUS_FIELDS = ("id", "title", "abstract", "authors", "categories", "date")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON invalido em {source}:{line_number}") from exc


def write_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_corpus(path: str | Path, validate: bool = True) -> list[dict]:
    documents = list(read_jsonl(path))
    if validate:
        validate_corpus(documents)
    return documents


def validate_corpus(documents: list[dict], minimum: int | None = None, maximum: int | None = None) -> None:
    if not documents:
        raise ValueError("Corpus vazio")
    seen: set[str] = set()
    for position, document in enumerate(documents, 1):
        missing = [field for field in REQUIRED_CORPUS_FIELDS if field not in document]
        if missing:
            raise ValueError(f"Documento {position} sem campos: {', '.join(missing)}")
        doc_id = str(document["id"]).strip()
        if not doc_id:
            raise ValueError(f"Documento {position} sem ID")
        if doc_id in seen:
            raise ValueError(f"ID duplicado no corpus: {doc_id}")
        seen.add(doc_id)
        if not str(document["title"]).strip() or not str(document["abstract"]).strip():
            raise ValueError(f"Documento {doc_id} sem titulo ou abstract")
    if minimum is not None and len(documents) < minimum:
        raise ValueError(f"Corpus tem {len(documents)} documentos; minimo exigido: {minimum}")
    if maximum is not None and len(documents) > maximum:
        raise ValueError(f"Corpus tem {len(documents)} documentos; maximo permitido: {maximum}")


def document_text(document: dict) -> str:
    return f"{document['title'].strip()}. {document['abstract'].strip()}"


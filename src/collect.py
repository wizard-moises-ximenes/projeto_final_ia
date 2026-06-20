from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, load_config
from .io_utils import read_jsonl, validate_corpus, write_jsonl


def _or_clause(prefix: str, values: list[str]) -> str:
    return " OR ".join(f'{prefix}:"{value}"' for value in values)


def build_family_query(family: dict[str, Any], categories: list[str]) -> str:
    concepts = _or_clause("all", family["concepts"])
    technology = _or_clause("all", family["technology"])
    category_clause = " OR ".join(f"cat:{category}" for category in categories)
    return f"({concepts}) AND ({technology}) AND ({category_clause})"


def _load_state(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        state = json.load(handle)
    normalized: dict[str, dict[str, Any]] = {}
    for key, value in state.items():
        if isinstance(value, dict):
            normalized[str(key)] = {
                "offset": int(value.get("offset", 0)),
                "accepted": int(value.get("accepted", 0)),
                "complete": bool(value.get("complete", False)),
            }
        else:
            normalized[str(key)] = {"offset": int(value), "accepted": 0, "complete": False}
    return normalized


def _save_state(path: Path, state: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, ensure_ascii=False)


def _existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(record.get("id") or record.get("arxiv_id")) for record in read_jsonl(path)}


def _to_record(result: Any, family_name: str) -> dict[str, Any]:
    arxiv_id = result.get_short_id().split("v")[0]
    return {
        "id": arxiv_id,
        "title": (result.title or "").strip(),
        "abstract": (result.summary or "").strip().replace("\n", " "),
        "authors": [author.name for author in result.authors],
        "categories": list(result.categories or []),
        "primary_category": result.primary_category,
        "date": result.published.date().isoformat() if result.published else None,
        "updated": result.updated.isoformat() if result.updated else None,
        "doi": result.doi,
        "url": result.entry_id,
        "pdf_url": result.pdf_url,
        "matched_family": family_name,
    }


def collect(config_path: str | Path, raw_path: Path, state_path: Path) -> None:
    try:
        import arxiv
    except ImportError as exc:
        raise RuntimeError("Dependencia 'arxiv' ausente. Execute: pip install -r requirements.txt") from exc

    config = load_config(config_path)["collection"]
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    seen = _existing_ids(raw_path)
    state = _load_state(state_path)
    client = arxiv.Client(
        page_size=int(config["page_size"]),
        delay_seconds=5,
        num_retries=8,
    )
    year_from = int(config["fallback_year_from"])
    year_to = int(config["year_to"])

    print(f"Registros ja presentes: {len(seen)}")
    for family_name, family in config["query_families"].items():
        query = build_family_query(family, config["categories"])
        family_state = state.setdefault(
            family_name,
            {"offset": 0, "accepted": 0, "complete": False},
        )
        if family_state["complete"]:
            print(f"\n[{family_name}] ja concluida; pulando.")
            continue
        offset = int(family_state["offset"])
        accepted = int(family_state["accepted"])
        attempts = 0
        print(f"\n[{family_name}] query: {query}")
        while accepted < int(config["target_per_family"]):
            search = arxiv.Search(
                query=query,
                max_results=int(config["max_results_per_family"]),
                sort_by=arxiv.SortCriterion.SubmittedDate,
                sort_order=arxiv.SortOrder.Descending,
            )
            try:
                consumed = 0
                with raw_path.open("a", encoding="utf-8") as handle:
                    for result in client.results(search, offset=offset):
                        consumed += 1
                        offset += 1
                        family_state["offset"] = offset
                        year = result.published.year if result.published else None
                        if year is None or year < year_from or year > year_to:
                            continue
                        record = _to_record(result, family_name)
                        if record["id"] in seen:
                            continue
                        if not record["title"] or len(record["abstract"]) < 50:
                            continue
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        handle.flush()
                        seen.add(record["id"])
                        accepted += 1
                        family_state["accepted"] = accepted
                        if accepted % 25 == 0:
                            _save_state(state_path, state)
                            print(f"[{family_name}] novos={accepted}, total_unico={len(seen)}, offset={offset}")
                        if accepted >= int(config["target_per_family"]):
                            break
                _save_state(state_path, state)
                if consumed == 0:
                    print(f"[{family_name}] API sem mais resultados no offset {offset}.")
                family_state["complete"] = accepted >= int(config["target_per_family"]) or consumed == 0
                _save_state(state_path, state)
                break
            except Exception as exc:
                attempts += 1
                _save_state(state_path, state)
                if attempts >= 6:
                    print(f"[{family_name}] interrompida apos {attempts} falhas: {exc}")
                    break
                wait = min(30 * (2 ** (attempts - 1)), 300)
                print(f"[{family_name}] falha: {exc}. Nova tentativa em {wait}s no offset {offset}.")
                time.sleep(wait)
        print(f"[{family_name}] coleta encerrada com {accepted} novos registros nesta execucao.")

    print(f"\nColeta concluida. Total unico aproximado: {len(seen)}")


def _stable_key(document: dict, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{document['id']}".encode("utf-8")).hexdigest()


def normalize_corpus(config_path: str | Path, raw_path: Path, corpus_path: Path) -> list[dict]:
    config = load_config(config_path)
    collection = config["collection"]
    seed = int(config["evaluation"]["random_seed"])
    merged: dict[str, dict] = {}
    families: dict[str, set[str]] = defaultdict(set)

    for raw in read_jsonl(raw_path):
        doc_id = str(raw.get("id") or raw.get("arxiv_id") or "").strip()
        if not doc_id:
            continue
        family = raw.get("matched_family")
        if family:
            families[doc_id].add(str(family))
        candidate = {
            "id": doc_id,
            "title": str(raw.get("title") or "").strip(),
            "abstract": " ".join(str(raw.get("abstract") or "").split()),
            "authors": list(raw.get("authors") or []),
            "categories": list(raw.get("categories") or []),
            "date": str(raw.get("date") or raw.get("published") or "")[:10],
            "doi": raw.get("doi"),
            "url": raw.get("url") or raw.get("entry_id"),
            "pdf_url": raw.get("pdf_url"),
        }
        if candidate["title"] and len(candidate["abstract"]) >= 50:
            merged[doc_id] = candidate

    def eligible(year_from: int) -> list[dict]:
        selected: list[dict] = []
        for document in merged.values():
            try:
                year = datetime.fromisoformat(document["date"]).year
            except ValueError:
                continue
            if year_from <= year <= int(collection["year_to"]):
                document = dict(document)
                document["matched_families"] = sorted(families[document["id"]])
                selected.append(document)
        return selected

    documents = eligible(int(collection["year_from"]))
    if len(documents) < int(collection["minimum_size"]):
        fallback = int(collection["fallback_year_from"])
        print(f"Apenas {len(documents)} documentos desde {collection['year_from']}; usando fallback {fallback}.")
        documents = eligible(fallback)

    documents.sort(key=lambda item: _stable_key(item, seed))
    documents = documents[: int(collection["target_size"])]
    validate_corpus(
        documents,
        minimum=int(collection["minimum_size"]),
        maximum=int(collection["maximum_size"]),
    )
    write_jsonl(corpus_path, documents)
    manifest = {
        "source": collection["source"],
        "corpus_size": len(documents),
        "unique_ids": len({document["id"] for document in documents}),
        "configured_year_from": collection["year_from"],
        "fallback_year_from": collection["fallback_year_from"],
        "year_to": collection["year_to"],
        "years": dict(sorted(Counter(document["date"][:4] for document in documents).items())),
        "top_categories": Counter(
            category for document in documents for category in document["categories"]
        ).most_common(15),
        "query_families": Counter(
            family for document in documents for family in document.get("matched_families", [])
        ),
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
    }
    manifest_path = corpus_path.with_name("corpus_manifest.json")
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(f"Corpus normalizado salvo em {corpus_path}: {len(documents)} documentos.")
    print(f"Manifesto da colecao salvo em {manifest_path}.")
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Coleta e normaliza artigos do ArXiv.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--raw", type=Path, default=Path("data/arxiv_raw.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--state", type=Path, default=Path("data/collection_state.json"))
    parser.add_argument("--normalize-only", action="store_true")
    args = parser.parse_args()

    if not args.normalize_only:
        collect(args.config, args.raw, args.state)
    normalize_corpus(args.config, args.raw, args.corpus)


if __name__ == "__main__":
    main()

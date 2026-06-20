from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, load_config
from .io_utils import document_text, load_corpus
from .preprocessing import normalize_dense_text


def corpus_fingerprint(documents: list[dict]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document["id"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(document_text(document).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera embeddings densos e manifesto dos indices.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    retrieval = config["retrieval"]
    collection = config["collection"]
    documents = load_corpus(
        args.corpus,
        validate=True,
    )
    if len(documents) < int(collection["minimum_size"]):
        raise ValueError(f"Corpus abaixo do minimo: {len(documents)}")

    args.artifacts.mkdir(parents=True, exist_ok=True)
    embeddings_path = args.artifacts / "dense_embeddings.npy"
    manifest_path = args.artifacts / "index_manifest.json"
    fingerprint = corpus_fingerprint(documents)

    if manifest_path.exists() and embeddings_path.exists() and not args.force:
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("corpus_fingerprint") == fingerprint and manifest.get("dense_model") == retrieval["dense_model"]:
            print("Indices ja estao atualizados; use --force para reconstruir.")
            return

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Dependencia 'sentence_transformers' ausente") from exc

    model = SentenceTransformer(retrieval["dense_model"])
    texts = [normalize_dense_text(document_text(document)) for document in documents]
    embeddings = model.encode(
        texts,
        batch_size=int(retrieval["embedding_batch_size"]),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    np.save(embeddings_path, embeddings)

    manifest = {
        "corpus_path": str(args.corpus.as_posix()),
        "corpus_size": len(documents),
        "corpus_fingerprint": fingerprint,
        "dense_model": retrieval["dense_model"],
        "embedding_shape": list(embeddings.shape),
        "bm25_k1": retrieval["bm25_k1"],
        "bm25_b": retrieval["bm25_b"],
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(f"Embeddings salvos em {embeddings_path}: shape={embeddings.shape}")


if __name__ == "__main__":
    main()


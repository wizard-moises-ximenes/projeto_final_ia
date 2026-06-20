from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from .io_utils import document_text
from .preprocessing import normalize_dense_text, tokenize


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if scores.ndim != 1:
        raise ValueError("Scores devem ser um vetor unidimensional")
    k = max(0, min(int(k), len(scores)))
    if k == 0:
        return np.array([], dtype=int)
    candidate = np.argpartition(scores, -k)[-k:]
    return candidate[np.argsort(scores[candidate])[::-1]]


class BM25Retriever:
    def __init__(self, documents: list[dict], k1: float = 1.5, b: float = 0.75):
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise RuntimeError("Dependencia 'rank_bm25' ausente") from exc

        self.documents = documents
        tokenized = [tokenize(document_text(document)) for document in documents]
        self.model = BM25Okapi(tokenized, k1=k1, b=b)

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        scores = np.asarray(self.model.get_scores(tokenize(query)), dtype=float)
        indices = top_indices(scores, k)
        return [(self.documents[index]["id"], float(scores[index])) for index in indices]


class DenseRetriever:
    def __init__(self, documents: list[dict], embeddings: np.ndarray, model_name: str):
        if len(documents) != len(embeddings):
            raise ValueError("Quantidade de documentos difere da quantidade de embeddings")
        self.documents = documents
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Dependencia 'sentence_transformers' ausente") from exc
            # Os indices so existem depois que build_indices baixa o modelo. Forcar o
            # cache local evita requisicoes HEAD desnecessarias em cada busca e permite
            # reproducao offline apos a preparacao inicial.
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        return self._model

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        query_embedding = self.model.encode(
            [normalize_dense_text(query)],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].astype(np.float32)
        scores = self.embeddings @ query_embedding
        indices = top_indices(scores, k)
        return [(self.documents[index]["id"], float(scores[index])) for index in indices]


def reciprocal_rank_fusion(
    rankings: Iterable[list[tuple[str, float]]],
    rrf_k: int = 60,
    top_k: int = 100,
) -> list[tuple[str, float]]:
    if rrf_k < 1:
        raise ValueError("rrf_k deve ser positivo")
    fused: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, 1):
            fused[doc_id] += 1.0 / (rrf_k + rank)
            best_rank[doc_id] = min(best_rank.get(doc_id, rank), rank)
    ordered = sorted(fused.items(), key=lambda item: (-item[1], best_rank[item[0]], item[0]))
    return ordered[:top_k]


def load_index_manifest(path: str | Path = "artifacts/index_manifest.json") -> dict:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Manifesto de indice nao encontrado: {source}")
    with source.open("r", encoding="utf-8") as handle:
        return json.load(handle)

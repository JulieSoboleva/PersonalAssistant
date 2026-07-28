"""Управление чтением и записью в векторную БД Pinecone."""

from __future__ import annotations

import os
import uuid
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

# Граница косинусного сходства (score из Pinecone при metric=cosine):
#   score <  порога → новая информация → вставляем новый слот
#   score >= порога → дубликат / вариация → обновляем существующий слот
COSINE_SIMILARITY_THRESHOLD = 0.85


class PineconeManager:
    """Фасад над Pinecone + OpenAI Embeddings.

    Namespace в индексе всегда равен ``chat_id``.
    """

    DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

    def __init__(
        self,
        *,
        pinecone_api_key: str | None = None,
        openai_api_key: str | None = None,
        openai_base_url: str | None = None,
        index_name: str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        load_dotenv()

        pinecone_api_key = pinecone_api_key or os.getenv("PINECONE_API_KEY")
        openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        openai_base_url = openai_base_url or os.getenv("OPENAI_BASE_URL")
        index_name = index_name or os.getenv("PINECONE_INDEX_NAME")

        if not pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is not set")
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        if not index_name:
            raise ValueError("PINECONE_INDEX_NAME is not set")

        self.embedding_model = embedding_model or self.DEFAULT_EMBEDDING_MODEL
        self.index_name = index_name

        openai_kwargs: dict[str, Any] = {"api_key": openai_api_key}
        if openai_base_url:
            openai_kwargs["base_url"] = openai_base_url

        self._openai = OpenAI(**openai_kwargs)
        self._pc = Pinecone(api_key=pinecone_api_key)
        self._index = self._pc.Index(index_name)

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Преобразует список текстов в векторы через OpenAI Embeddings."""
        if not texts:
            return []

        response = self._openai.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        # API гарантирует порядок по index
        sorted_data = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in sorted_data]

    def embed_text(self, text: str) -> list[float]:
        """Преобразует один текст в вектор."""
        return self.embed_texts([text])[0]

    # ------------------------------------------------------------------
    # Write (долговременная память с дедупликацией)
    # ------------------------------------------------------------------

    def remember_text(
        self,
        chat_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        *,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Записывает фрагмент в память с учётом косинусного сходства.

        Ищет ближайший сохранённый фрагмент в namespace ``chat_id``.
        При низком сходстве создаёт новый слот, при высоком — обновляет
        существующий (тот же id, новый текст и вектор).
        """
        results = self.remember_texts(
            chat_id,
            [text],
            metadata=[metadata or {}],
            threshold=threshold,
        )
        return results[0]

    def remember_texts(
        self,
        chat_id: str,
        texts: list[str],
        metadata: list[dict[str, Any]] | None = None,
        *,
        threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Пакетная запись в память с дедупликацией по косинусному сходству.

        Для каждого текста возвращает словарь:
        ``{"action": "inserted"|"updated", "id": ..., "score": float|None, ...}``.
        """
        if not texts:
            return []

        if metadata is None:
            metadata = [{} for _ in texts]
        if len(metadata) != len(texts):
            raise ValueError("metadata length must match texts length")

        similarity_threshold = (
            COSINE_SIMILARITY_THRESHOLD if threshold is None else threshold
        )

        vectors = self.embed_texts(texts)
        results: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []

        for values, text, meta in zip(vectors, texts, metadata):
            matches = self.query_by_vector(
                chat_id=chat_id,
                vector=values,
                top_k=1,
                include_metadata=True,
                include_values=False,
            )

            best = matches[0] if matches else None
            score = float(best["score"]) if best and best.get("score") is not None else None

            if best is not None and score is not None and score >= similarity_threshold:
                vector_id = str(best["id"])
                action = "updated"
            else:
                vector_id = str(uuid.uuid4())
                action = "inserted"

            record_meta = {**meta, "text": text}
            records.append(
                {
                    "id": vector_id,
                    "values": values,
                    "metadata": record_meta,
                }
            )
            results.append(
                {
                    "action": action,
                    "id": vector_id,
                    "score": score,
                    "text": text,
                }
            )

        self._index.upsert(vectors=records, namespace=str(chat_id))
        return results

    # ------------------------------------------------------------------
    # Write (низкоуровневый upsert без дедупликации)
    # ------------------------------------------------------------------

    def upsert_texts(
        self,
        chat_id: str,
        texts: list[str],
        ids: list[str] | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Эмбеддит тексты и записывает (upsert) в namespace ``chat_id``.

        Текст сохраняется в metadata под ключом ``text``.
        """
        if not texts:
            return {"upserted_count": 0}

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]
        if len(ids) != len(texts):
            raise ValueError("ids length must match texts length")

        if metadata is None:
            metadata = [{} for _ in texts]
        if len(metadata) != len(texts):
            raise ValueError("metadata length must match texts length")

        vectors = self.embed_texts(texts)
        records = []
        for vector_id, values, text, meta in zip(ids, vectors, texts, metadata):
            record_meta = {**meta, "text": text}
            records.append(
                {
                    "id": vector_id,
                    "values": values,
                    "metadata": record_meta,
                }
            )

        response = self._index.upsert(vectors=records, namespace=str(chat_id))
        return self._normalize_upsert_response(response)

    def upsert_vectors(
        self,
        chat_id: str,
        vectors: list[list[float]],
        ids: list[str],
        metadata: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Записывает готовые векторы (upsert) в namespace ``chat_id``."""
        if not vectors:
            return {"upserted_count": 0}

        if len(ids) != len(vectors):
            raise ValueError("ids length must match vectors length")

        if metadata is None:
            metadata = [{} for _ in vectors]
        if len(metadata) != len(vectors):
            raise ValueError("metadata length must match vectors length")

        records = [
            {"id": vector_id, "values": values, "metadata": meta}
            for vector_id, values, meta in zip(ids, vectors, metadata)
        ]
        response = self._index.upsert(vectors=records, namespace=str(chat_id))
        return self._normalize_upsert_response(response)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def query_by_text(
        self,
        chat_id: str,
        text: str,
        top_k: int = 5,
        filter: dict[str, Any] | None = None,
        include_metadata: bool = True,
        include_values: bool = False,
    ) -> list[dict[str, Any]]:
        """Поиск похожих записей по тексту (через embedding)."""
        vector = self.embed_text(text)
        return self.query_by_vector(
            chat_id=chat_id,
            vector=vector,
            top_k=top_k,
            filter=filter,
            include_metadata=include_metadata,
            include_values=include_values,
        )

    def query_by_vector(
        self,
        chat_id: str,
        vector: list[float],
        top_k: int = 5,
        filter: dict[str, Any] | None = None,
        include_metadata: bool = True,
        include_values: bool = False,
    ) -> list[dict[str, Any]]:
        """Поиск похожих записей по готовому вектору."""
        kwargs: dict[str, Any] = {
            "vector": vector,
            "top_k": top_k,
            "namespace": str(chat_id),
            "include_metadata": include_metadata,
            "include_values": include_values,
        }
        if filter is not None:
            kwargs["filter"] = filter

        response = self._index.query(**kwargs)
        matches = getattr(response, "matches", None) or response.get("matches", [])
        return [self._normalize_match(match) for match in matches]

    def fetch(self, chat_id: str, ids: list[str]) -> dict[str, dict[str, Any]]:
        """Получает записи по списку id из namespace ``chat_id``."""
        if not ids:
            return {}

        response = self._index.fetch(ids=ids, namespace=str(chat_id))
        vectors = getattr(response, "vectors", None)
        if vectors is None and isinstance(response, dict):
            vectors = response.get("vectors", {})

        result: dict[str, dict[str, Any]] = {}
        for vector_id, record in (vectors or {}).items():
            result[vector_id] = self._normalize_record(record)
        return result

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_by_ids(self, chat_id: str, ids: list[str]) -> None:
        """Удаляет записи по списку id."""
        if not ids:
            return
        self._index.delete(ids=ids, namespace=str(chat_id))

    def delete_by_filter(self, chat_id: str, filter: dict[str, Any]) -> None:
        """Удаляет записи по metadata-фильтру."""
        if not filter:
            raise ValueError("filter must be a non-empty dict")
        self._index.delete(filter=filter, namespace=str(chat_id))

    # ------------------------------------------------------------------
    # Stats / update metadata
    # ------------------------------------------------------------------

    def get_index_stats(self) -> dict[str, Any]:
        """Возвращает статистику индекса (векторы, namespaces, размерность)."""
        response = self._index.describe_index_stats()
        if isinstance(response, dict):
            return dict(response)

        namespaces_raw = getattr(response, "namespaces", None) or {}
        namespaces: dict[str, Any] = {}
        for name, info in namespaces_raw.items():
            if isinstance(info, dict):
                namespaces[name] = info
            else:
                namespaces[name] = {
                    "vector_count": getattr(info, "vector_count", 0),
                }

        return {
            "dimension": getattr(response, "dimension", None),
            "index_fullness": getattr(response, "index_fullness", None),
            "total_vector_count": getattr(response, "total_vector_count", 0),
            "namespaces": namespaces,
        }

    def update_vector_metadata(
        self,
        vector_id: str,
        metadata: dict[str, Any],
        namespace: str,
    ) -> None:
        """Обновляет (частично мержит) metadata вектора в указанном namespace."""
        if not vector_id:
            raise ValueError("vector_id must be a non-empty string")
        if not metadata:
            raise ValueError("metadata must be a non-empty dict")
        self._index.update(
            id=vector_id,
            set_metadata=metadata,
            namespace=str(namespace),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_upsert_response(response: Any) -> dict[str, Any]:
        if isinstance(response, dict):
            return {"upserted_count": response.get("upserted_count", 0)}
        return {"upserted_count": getattr(response, "upserted_count", 0)}

    @staticmethod
    def _normalize_match(match: Any) -> dict[str, Any]:
        if isinstance(match, dict):
            return {
                "id": match.get("id"),
                "score": match.get("score"),
                "values": match.get("values"),
                "metadata": match.get("metadata") or {},
            }
        return {
            "id": getattr(match, "id", None),
            "score": getattr(match, "score", None),
            "values": getattr(match, "values", None),
            "metadata": getattr(match, "metadata", None) or {},
        }

    @staticmethod
    def _normalize_record(record: Any) -> dict[str, Any]:
        if isinstance(record, dict):
            return {
                "id": record.get("id"),
                "values": record.get("values"),
                "metadata": record.get("metadata") or {},
            }
        return {
            "id": getattr(record, "id", None),
            "values": getattr(record, "values", None),
            "metadata": getattr(record, "metadata", None) or {},
        }

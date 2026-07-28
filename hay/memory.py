"""Долговременная память через Haystack PineconeDocumentStore."""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any

from dotenv import load_dotenv
from haystack import Document
from haystack.components.embedders import OpenAITextEmbedder
from haystack.utils import Secret
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore

load_dotenv()

logger = logging.getLogger(__name__)

COSINE_SIMILARITY_THRESHOLD = 0.85
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
DEFAULT_TOP_K = 6
WRITE_ATTEMPTS = 3


def namespace_for_chat(chat_id: str) -> str:
    return f"hay_{chat_id}"


class HaystackMemory:
    """Память на PineconeDocumentStore с OpenAI embeddings и cosine-дедупом.

    Для каждого ``chat_id`` используется отдельный Pinecone namespace ``hay_{chat_id}``.
    """

    def __init__(
        self,
        *,
        index_name: str | None = None,
        embedding_model: str = EMBEDDING_MODEL,
        dimension: int = EMBEDDING_DIMENSION,
        similarity_threshold: float = COSINE_SIMILARITY_THRESHOLD,
    ) -> None:
        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME")
        if not self.index_name:
            raise ValueError("PINECONE_INDEX_NAME is not set")
        if not os.getenv("PINECONE_API_KEY"):
            raise ValueError("PINECONE_API_KEY is not set")
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is not set")

        self.embedding_model = embedding_model
        self.dimension = dimension
        self.similarity_threshold = similarity_threshold
        self._api_base_url = os.getenv("OPENAI_BASE_URL") or None

        self._text_embedder = OpenAITextEmbedder(
            api_key=Secret.from_env_var("OPENAI_API_KEY"),
            model=self.embedding_model,
            api_base_url=self._api_base_url,
        )
        self._stores: dict[str, PineconeDocumentStore] = {}

    def _get_store(self, chat_id: str) -> PineconeDocumentStore:
        ns = namespace_for_chat(chat_id)
        store = self._stores.get(ns)
        if store is None:
            store = PineconeDocumentStore(
                index=self.index_name,
                namespace=ns,
                dimension=self.dimension,
                metric="cosine",
                show_progress=False,
                batch_size=1,
            )
            self._stores[ns] = store
        return store

    def search(self, chat_id: str, query: str, top_k: int = DEFAULT_TOP_K) -> list[Document]:
        """Семантический поиск по памяти пользователя."""
        store = self._get_store(chat_id)
        try:
            emb = self._text_embedder.run(text=query)
            retriever = PineconeEmbeddingRetriever(document_store=store, top_k=top_k)
            result = retriever.run(query_embedding=emb["embedding"])
            return list(result.get("documents") or [])
        except Exception:
            logger.exception("Ошибка поиска памяти chat_id=%s", chat_id)
            return []

    def format_documents(self, documents: list[Document]) -> str:
        if not documents:
            return "Релевантных записей в долгосрочной памяти нет."

        lines: list[str] = []
        for doc in documents:
            meta = doc.meta or {}
            role = meta.get("role", "memory")
            score = getattr(doc, "score", None)
            score_part = f", score={score:.3f}" if isinstance(score, (int, float)) else ""
            content = (doc.content or "").strip()
            if not content:
                continue
            lines.append(f"- [{role}{score_part}] {content}")
        return "\n".join(lines) if lines else "Релевантных записей в долгосрочной памяти нет."

    def remember_user_message(self, chat_id: str, user_text: str) -> None:
        """Сохраняет в Pinecone только текст сообщения пользователя."""
        self._remember_text(chat_id, user_text, role="user")

    def remember_turn(
        self,
        chat_id: str,
        user_text: str,
        assistant_text: str | None = None,
    ) -> None:
        """Совместимый алиас: в память пишется только ``user_text``."""
        _ = assistant_text
        self.remember_user_message(chat_id, user_text)

    def _write_documents(self, store: PineconeDocumentStore, documents: list[Document]) -> int:
        """Запись через формат PineconeDocumentStore + dict upsert с ретраями.

        На Pinecone SDK 9 batched ``write_documents`` иногда возвращает upserted_count=0
        при обрыве соединения, поэтому пишем одним batch в dict-формате.
        """
        store._initialize_index()
        assert store._index is not None

        prepared = store._convert_documents_to_pinecone_format(documents)
        vectors = [
            {"id": doc_id, "values": values, "metadata": meta}
            for doc_id, values, meta in prepared
        ]

        last_error: Exception | None = None
        for attempt in range(1, WRITE_ATTEMPTS + 1):
            try:
                result = store._index.upsert(vectors=vectors, namespace=store.namespace)
                upserted = getattr(result, "upserted_count", None)
                if upserted is None and isinstance(result, dict):
                    upserted = result.get("upserted_count", 0)
                upserted = int(upserted or 0)
                if upserted > 0:
                    return upserted
                logger.warning(
                    "Pinecone upsert вернул upserted_count=%s (попытка %s/%s, ns=%s)",
                    upserted,
                    attempt,
                    WRITE_ATTEMPTS,
                    store.namespace,
                )
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Pinecone upsert ошибка (попытка %s/%s, ns=%s): %s",
                    attempt,
                    WRITE_ATTEMPTS,
                    store.namespace,
                    exc,
                )
            time.sleep(1.2 * attempt)

        if last_error is not None:
            raise last_error
        raise RuntimeError(
            f"Pinecone upsert не записал документы в namespace={store.namespace}"
        )

    def _remember_text(self, chat_id: str, text: str, *, role: str) -> dict[str, Any]:
        text = (text or "").strip()
        if not text:
            return {"action": "skipped"}

        store = self._get_store(chat_id)
        emb = self._text_embedder.run(text=text)
        query_embedding = emb["embedding"]

        best = None
        score = None
        try:
            retriever = PineconeEmbeddingRetriever(document_store=store, top_k=1)
            matches = list(
                retriever.run(query_embedding=query_embedding).get("documents") or []
            )
            best = matches[0] if matches else None
            score = getattr(best, "score", None) if best is not None else None
        except Exception as exc:
            logger.warning(
                "Не удалось проверить дубликаты в памяти chat_id=%s (%s) — пишем новый слот",
                chat_id,
                exc,
            )

        if (
            best is not None
            and isinstance(score, (int, float))
            and float(score) >= self.similarity_threshold
        ):
            doc_id = best.id
            action = "updated"
        else:
            doc_id = str(uuid.uuid4())
            action = "inserted"

        document = Document(
            id=doc_id,
            content=text,
            meta={"role": role, "chat_id": str(chat_id), "type": "dialogue"},
            embedding=query_embedding,
        )
        upserted = self._write_documents(store, [document])
        logger.info(
            "Memory %s id=%s role=%s score=%s upserted=%s chat_id=%s",
            action,
            doc_id,
            role,
            f"{float(score):.3f}" if isinstance(score, (int, float)) else None,
            upserted,
            chat_id,
        )
        return {"action": action, "id": doc_id, "score": score, "upserted": upserted}

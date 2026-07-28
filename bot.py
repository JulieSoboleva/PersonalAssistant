"""Telegram-бот-помощник с долговременной памятью в Pinecone."""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections import defaultdict, deque
from typing import Any

import telebot
from dotenv import load_dotenv
from openai import OpenAI

from pinecone_manager import PineconeManager

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("dialog_bot")

TG_TOKEN = os.getenv("TG_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")

SHORT_TERM_LIMIT = 10
MEMORY_TOP_K = 6
# Порог «та же тема» для фактов: ниже COSINE_SIMILARITY_THRESHOLD (0.85),
# иначе противоречия («хочет / не хочет на Марс») создают второй слот.
FACT_TOPIC_THRESHOLD = 0.5

if not TG_TOKEN:
    raise ValueError("TG_TOKEN is not set")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set")

bot = telebot.TeleBot(TG_TOKEN, parse_mode=None)
memory = PineconeManager()

openai_kwargs: dict[str, Any] = {"api_key": OPENAI_API_KEY}
if OPENAI_BASE_URL:
    openai_kwargs["base_url"] = OPENAI_BASE_URL
llm = OpenAI(**openai_kwargs)

# chat_id -> последние реплики {"role": "user"|"assistant", "content": str}
short_term: dict[str, deque[dict[str, str]]] = defaultdict(
    lambda: deque(maxlen=SHORT_TERM_LIMIT)
)

SYSTEM_PROMPT = """\
Ты — дружелюбный персональный помощник в Telegram.
Отвечай на русском, кратко и по делу, если пользователь не просит иначе.
Используй долгосрочную память о пользователе, когда она релевантна.
Если в памяти есть факты о человеке — опирайся на них, не выдумывай противоречий.
Если в памяти есть прошлый ответ (qa) на похожий вопрос — опирайся на него
или кратко переиспользуй, уточняя детали при необходимости.
"""

FACT_EXTRACTION_PROMPT = """\
Извлеки из реплики пользователя актуальные устойчивые факты
(имя, предпочтения, цели, важные детали жизни, договорённости).

Если пользователь меняет мнение — верни только АКТУАЛЬНУЮ формулировку
(например: «Пользователь не хочет лететь на Марс»), без старой версии.

Верни ТОЛЬКО JSON-массив строк. Если новых фактов нет — верни [].
Не включай разовые реплики, вопросы и слова ассистента.
Примеры: ["Пользователя зовут Юлия", "Любит Python"].
"""


def _chat_id(message: telebot.types.Message) -> str:
    return str(message.chat.id)


def _format_memories(matches: list[dict[str, Any]]) -> str:
    if not matches:
        return "Релевантных записей в долгосрочной памяти нет."

    lines: list[str] = []
    for match in matches:
        meta = match.get("metadata") or {}
        kind = meta.get("type", "memory")
        score = match.get("score")
        score_part = f", score={score:.3f}" if isinstance(score, (int, float)) else ""

        if kind == "qa":
            question = meta.get("question") or ""
            answer = meta.get("answer") or ""
            text = meta.get("text") or ""
            if question and answer:
                body = f"Вопрос: {question}\n  Ответ: {answer}"
            else:
                body = text
            if not body:
                continue
            lines.append(f"- [qa{score_part}] {body}")
            continue

        text = meta.get("text")
        if not text:
            continue
        role = meta.get("role")
        role_part = f", role={role}" if role else ""
        lines.append(f"- [{kind}{role_part}{score_part}] {text}")
    return "\n".join(lines) if lines else "Релевантных записей в долгосрочной памяти нет."


def _retrieve_memories(chat_id: str, query: str) -> list[dict[str, Any]]:
    try:
        return memory.query_by_text(
            chat_id=chat_id,
            text=query,
            top_k=MEMORY_TOP_K,
            include_metadata=True,
        )
    except Exception:
        logger.exception("Не удалось прочитать память для chat_id=%s", chat_id)
        return []


def _build_messages(
    chat_id: str,
    user_text: str,
    matches: list[dict[str, Any]],
) -> list[dict[str, str]]:
    memory_block = _format_memories(matches)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "system",
            "content": f"Долгосрочная память о пользователе:\n{memory_block}",
        },
    ]
    messages.extend(short_term[chat_id])
    messages.append({"role": "user", "content": user_text})
    return messages


def _chat_completion(messages: list[dict[str, str]]) -> str:
    response = llm.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.7,
    )
    content = response.choices[0].message.content
    return (content or "").strip() or "Извини, не удалось сформировать ответ."


def _append_short_term(chat_id: str, role: str, content: str) -> None:
    short_term[chat_id].append({"role": role, "content": content})


def _remember_qa(chat_id: str, question: str, answer: str) -> None:
    """Сохраняет пару вопрос→ответ для переиспользования при похожих вопросах.

    В индекс кладётся эмбеддинг вопроса; текст ответа — в metadata.
    Служебные ответы (/start, /help, /reset, ошибки) сюда не попадают.
    """
    try:
        matches = memory.query_by_text(
            chat_id=chat_id,
            text=question,
            top_k=1,
            filter={"type": {"$eq": "qa"}},
            include_metadata=True,
        )
        best = matches[0] if matches else None
        score = (
            float(best["score"])
            if best and best.get("score") is not None
            else None
        )

        display = f"Вопрос: {question}\nОтвет: {answer}"
        meta = {
            "type": "qa",
            "role": "assistant",
            "question": question,
            "answer": answer,
            "text": display,
        }
        vector = memory.embed_text(question)

        if best is not None and score is not None and score >= 0.85:
            vector_id = str(best["id"])
            action = "updated"
        else:
            vector_id = str(uuid.uuid4())
            action = "inserted"

        memory.upsert_vectors(
            chat_id,
            [vector],
            ids=[vector_id],
            metadata=[meta],
        )
        logger.info(
            "QA %s id=%s score=%s chat_id=%s",
            action,
            vector_id,
            f"{score:.3f}" if score is not None else None,
            chat_id,
        )
    except Exception:
        logger.exception("Не удалось сохранить QA для chat_id=%s", chat_id)


def _extract_facts(chat_id: str, user_text: str) -> list[str]:
    try:
        response = llm.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": FACT_EXTRACTION_PROMPT},
                {"role": "user", "content": user_text},
            ],
            temperature=0,
        )
        raw = (response.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
        data = json.loads(raw)
        if not isinstance(data, list):
            return []
        return [str(item).strip() for item in data if str(item).strip()]
    except Exception:
        logger.exception("Не удалось извлечь факты для chat_id=%s", chat_id)
        return []


def _remember_facts(chat_id: str, facts: list[str]) -> None:
    """Пишет факты с обновлением слота той же темы (в т.ч. при противоречии)."""
    for fact in facts:
        try:
            matches = memory.query_by_text(
                chat_id=chat_id,
                text=fact,
                top_k=5,
                filter={"type": {"$eq": "fact"}},
                include_metadata=True,
            )
            related = [
                m
                for m in matches
                if m.get("score") is not None
                and float(m["score"]) >= FACT_TOPIC_THRESHOLD
            ]

            if related:
                primary_id = str(related[0]["id"])
                memory.upsert_texts(
                    chat_id,
                    [fact],
                    ids=[primary_id],
                    metadata=[{"type": "fact"}],
                )
                stale_ids = [str(m["id"]) for m in related[1:]]
                if stale_ids:
                    memory.delete_by_ids(chat_id, stale_ids)
                logger.info(
                    "Факт обновлён id=%s score=%.3f removed=%s chat_id=%s",
                    primary_id,
                    float(related[0]["score"]),
                    stale_ids,
                    chat_id,
                )
            else:
                memory.upsert_texts(
                    chat_id,
                    [fact],
                    metadata=[{"type": "fact"}],
                )
                logger.info("Факт вставлен chat_id=%s", chat_id)
        except Exception:
            logger.exception("Не удалось сохранить факт для chat_id=%s", chat_id)


@bot.message_handler(commands=["start", "help"])
def handle_start(message: telebot.types.Message) -> None:
    bot.reply_to(
        message,
        "Привет! Я персональный помощник с памятью.\n\n"
        "Пиши мне как обычно — я запомню важное о тебе "
        "и буду учитывать это в следующих ответах.\n\n"
        "Команды:\n"
        "/start — это сообщение\n"
        "/reset — очистить краткосрочную память текущего диалога",
    )


@bot.message_handler(commands=["reset"])
def handle_reset(message: telebot.types.Message) -> None:
    chat_id = _chat_id(message)
    short_term[chat_id].clear()
    bot.reply_to(
        message,
        "Краткосрочная память диалога очищена. "
        "Долгосрочные факты в Pinecone сохранены.",
    )


@bot.message_handler(content_types=["text"])
def handle_text(message: telebot.types.Message) -> None:
    chat_id = _chat_id(message)
    user_text = (message.text or "").strip()
    if not user_text:
        return

    bot.send_chat_action(message.chat.id, "typing")

    matches = _retrieve_memories(chat_id, user_text)
    messages = _build_messages(chat_id, user_text, matches)

    try:
        answer = _chat_completion(messages)
    except Exception:
        logger.exception("Ошибка LLM для chat_id=%s", chat_id)
        bot.reply_to(message, "Сейчас не получается ответить. Попробуй ещё раз чуть позже.")
        return

    _append_short_term(chat_id, "user", user_text)
    _append_short_term(chat_id, "assistant", answer)

    _remember_qa(chat_id, user_text, answer)

    facts = _extract_facts(chat_id, user_text)
    if facts:
        _remember_facts(chat_id, facts)
        logger.info("Обработано фактов=%s для chat_id=%s", len(facts), chat_id)

    bot.reply_to(message, answer)


def main() -> None:
    logger.info("Бот запущен (модель=%s)", CHAT_MODEL)
    bot.infinity_polling(skip_pending=True, timeout=60, long_polling_timeout=60)


if __name__ == "__main__":
    main()

"""Telegram-бот на Haystack Agent + PineconeDocumentStore."""

from __future__ import annotations

import logging
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import telebot
from dotenv import load_dotenv

# Позволяет запускать файл как скрипт: python hay/hay-telegram-bot.py
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hay.agent import build_agent, run_agent
from hay.memory import HaystackMemory
from hay.tools_dogs import DogToolContext

load_dotenv(_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hay_telegram_bot")

TG_TOKEN = os.getenv("TG_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
SHORT_TERM_LIMIT = 10

if not TG_TOKEN:
    raise ValueError("TG_TOKEN is not set")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set")

bot = telebot.TeleBot(TG_TOKEN, parse_mode=None)
memory = HaystackMemory()

# chat_id -> последние реплики {"role": "user"|"assistant", "content": str}
short_term: dict[str, deque[dict[str, str]]] = defaultdict(
    lambda: deque(maxlen=SHORT_TERM_LIMIT)
)


def _chat_id(message: telebot.types.Message) -> str:
    return str(message.chat.id)


@bot.message_handler(commands=["start", "help"])
def handle_start(message: telebot.types.Message) -> None:
    bot.reply_to(
        message,
        "Привет! Я Haystack-помощник с памятью в Pinecone и tool-calling.\n\n"
        "Умею:\n"
        "• помнить контекст диалога\n"
        "• факты о собаках и кошках\n"
        "• показать случайную собаку с описанием породы\n"
        "• подсказать погоду в городе\n"
        "• конвертировать валюты\n\n"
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
        "Долгосрочные записи в Pinecone (namespace hay_*) сохранены.",
    )


@bot.message_handler(content_types=["text"])
def handle_text(message: telebot.types.Message) -> None:
    chat_id = _chat_id(message)
    user_text = (message.text or "").strip()
    if not user_text:
        return

    bot.send_chat_action(message.chat.id, "typing")

    dog_ctx = DogToolContext()
    history = list(short_term[chat_id])

    try:
        agent = build_agent(memory, chat_id, dog_ctx)
        answer = run_agent(agent, history, user_text)
    except Exception:
        logger.exception("Ошибка Agent для chat_id=%s", chat_id)
        bot.reply_to(
            message,
            "Сейчас не получается ответить. Попробуй ещё раз чуть позже.",
        )
        return

    if dog_ctx.image_url:
        try:
            caption = (answer or "")[:1024] or None
            bot.send_photo(message.chat.id, dog_ctx.image_url, caption=caption)
            if answer and len(answer) > 1024:
                bot.send_message(message.chat.id, answer)
        except Exception:
            logger.exception("Не удалось отправить фото chat_id=%s", chat_id)
            bot.reply_to(message, answer)
    else:
        bot.reply_to(message, answer)

    short_term[chat_id].append({"role": "user", "content": user_text})
    short_term[chat_id].append({"role": "assistant", "content": answer})

    try:
        memory.remember_user_message(chat_id, user_text)
    except Exception:
        logger.exception("Не удалось сохранить память для chat_id=%s", chat_id)


def main() -> None:
    logger.info("Haystack-бот запущен (модель=%s)", CHAT_MODEL)
    bot.infinity_polling(skip_pending=True, timeout=60, long_polling_timeout=60)


if __name__ == "__main__":
    main()

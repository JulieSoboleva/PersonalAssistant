"""Сборка Haystack Agent с памятью и dog-tools."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.tools import create_tool_from_function
from haystack.utils import Secret

from hay.memory import HaystackMemory
from hay.tools_dogs import DogToolContext, build_dog_tools
from hay.tools_extra import build_extra_tools

load_dotenv()

SYSTEM_PROMPT = """\
Ты — умный персональный помощник в Telegram.
Общайся по-русски, тепло и по делу, как реальный ассистент, который помнит человека.

Правила работы с памятью:
- Перед ответом на вопросы о пользователе, прошлых договорённостях, предпочтениях
  или продолжении старых тем ОБЯЗАТЕЛЬНО вызови инструмент memory_search.
- Опирайся на найденный контекст; не выдумывай факты о человеке.
- Если память пуста — честно скажи, что пока не помнишь, и уточни детали.

Доступные внешние инструменты:
- dog_fact — факт о собаках.
- dog_image_describe — картинка собаки + описание породы (фото бот отправит сам).
- cat_fact — факт о кошках.
- get_weather — текущая погода по названию города.
- convert_currency — конвертация валют (коды ISO: USD, EUR, GBP и т.д.).

Если для ответа нужны свежие внешние данные — вызывай соответствующий инструмент,
не выдумывай погоду, курсы и факты.

Не упоминай внутренние имена инструментов без необходимости.
"""


def _chat_generator() -> OpenAIChatGenerator:
    model = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    api_base_url = os.getenv("OPENAI_BASE_URL") or None
    return OpenAIChatGenerator(
        api_key=Secret.from_env_var("OPENAI_API_KEY"),
        model=model,
        api_base_url=api_base_url,
    )


_SHARED_GENERATOR: OpenAIChatGenerator | None = None


def get_chat_generator() -> OpenAIChatGenerator:
    global _SHARED_GENERATOR
    if _SHARED_GENERATOR is None:
        _SHARED_GENERATOR = _chat_generator()
    return _SHARED_GENERATOR


def build_memory_search_tool(memory: HaystackMemory, chat_id: str):
    def memory_search(query: str) -> str:
        """Искать в долгосрочной памяти пользователя релевантный контекст диалога.

        Вызывай с кратким поисковым запросом (имя, тема, предпочтение и т.п.),
        когда нужен прошлый контекст о пользователе.
        """
        try:
            docs = memory.search(chat_id, query)
            return memory.format_documents(docs)
        except Exception as exc:
            return f"Не удалось прочитать память: {exc}"

    return create_tool_from_function(memory_search)


def build_agent(
    memory: HaystackMemory,
    chat_id: str,
    dog_ctx: DogToolContext,
) -> Agent:
    tools = [
        build_memory_search_tool(memory, chat_id),
        *build_dog_tools(dog_ctx),
        *build_extra_tools(),
    ]
    return Agent(
        chat_generator=get_chat_generator(),
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        exit_conditions=["text"],
        max_agent_steps=12,
        raise_on_tool_invocation_failure=False,
    )


def history_to_messages(history: list[dict[str, str]]) -> list[ChatMessage]:
    messages: list[ChatMessage] = []
    for item in history:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            messages.append(ChatMessage.from_user(content))
        elif role == "assistant":
            messages.append(ChatMessage.from_assistant(content))
    return messages


def run_agent(
    agent: Agent,
    history: list[dict[str, str]],
    user_text: str,
) -> str:
    messages = history_to_messages(history)
    messages.append(ChatMessage.from_user(user_text))
    result: dict[str, Any] = agent.run(messages=messages)

    last = result.get("last_message")
    if last is not None and getattr(last, "text", None):
        return str(last.text).strip()

    all_messages = result.get("messages") or []
    if all_messages:
        text = getattr(all_messages[-1], "text", None)
        if text:
            return str(text).strip()

    return "Извини, не удалось сформировать ответ."

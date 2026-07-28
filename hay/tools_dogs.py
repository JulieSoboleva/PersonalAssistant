"""Демо-инструменты: факт о собаках и описание случайной картинки."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import httpx
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)

DOG_FACT_URL = "https://dogapi.dog/api/v2/facts"
DOG_IMAGE_URL = "https://dog.ceo/api/breeds/image/random"
VISION_PROMPT = """\
Определи породу собаки на изображении (или наиболее вероятную).
Кратко опиши внешность и дай короткую предысторию породы:
откуда произошла, для чего выводилась, характерные черты.
Отвечай на русском, 4–8 предложений, без Markdown-заголовков.
"""


@dataclass
class DogToolContext:
    """Общий контекст запроса: URL картинки для отправки в Telegram."""

    image_url: str | None = None
    description: str | None = None
    extras: dict = field(default_factory=dict)

    def clear(self) -> None:
        self.image_url = None
        self.description = None
        self.extras.clear()


def _openai_client() -> OpenAI:
    kwargs: dict = {"api_key": os.getenv("OPENAI_API_KEY")}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def fetch_dog_fact() -> str:
    """Получить случайный факт о собаках с бесплатного API."""
    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.get(DOG_FACT_URL)
            response.raise_for_status()
            payload = response.json()
        data = payload.get("data") or []
        if not data:
            return "Не удалось получить факт о собаках: пустой ответ API."
        attributes = (data[0] or {}).get("attributes") or {}
        body = (attributes.get("body") or "").strip()
        return body or "Факт о собаках пришёл пустым."
    except Exception as exc:
        logger.exception("dog_fact failed")
        return f"Ошибка при запросе факта о собаках: {exc}"


def fetch_and_describe_dog_image(ctx: DogToolContext) -> str:
    """Случайная картинка собаки + описание породы через OpenAI Vision."""
    try:
        with httpx.Client(timeout=20.0) as client:
            response = client.get(DOG_IMAGE_URL)
            response.raise_for_status()
            image_url = (response.json() or {}).get("message")
        if not image_url:
            return "Не удалось получить картинку собаки: пустой ответ API."

        model = os.getenv("CHAT_MODEL", "gpt-4o-mini")
        client = _openai_client()
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url},
                        },
                    ],
                }
            ],
            temperature=0.4,
        )
        description = (completion.choices[0].message.content or "").strip()
        if not description:
            description = "Не удалось сформировать описание породы."

        ctx.image_url = image_url
        ctx.description = description
        return (
            f"IMAGE_URL: {image_url}\n\n"
            f"Описание:\n{description}\n\n"
            "Передай пользователю описание породы. "
            "Картинку бот отправит в Telegram отдельно."
        )
    except Exception as exc:
        logger.exception("dog_image_describe failed")
        return f"Ошибка при получении/описании картинки собаки: {exc}"


def build_dog_tools(ctx: DogToolContext):
    """Создаёт Haystack Tool для текущего запроса (с общим ctx)."""
    from haystack.tools import create_tool_from_function

    def dog_fact() -> str:
        """Получить случайный интересный факт о собаках из внешнего API."""
        return fetch_dog_fact()

    def dog_image_describe() -> str:
        """Получить случайную картинку собаки, определить породу и кратко рассказать её историю.

        Используй, когда пользователь просит показать собаку, картинку/фото собаки
        или описать случайную породу по изображению.
        """
        return fetch_and_describe_dog_image(ctx)

    return [
        create_tool_from_function(dog_fact),
        create_tool_from_function(dog_image_describe),
    ]


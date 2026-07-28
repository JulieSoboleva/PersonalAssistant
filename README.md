# PersonalAssistant

Telegram-бот — персональный помощник с долговременной памятью в Pinecone и (опционально) tool-calling агентом на Haystack.

В репозитории два независимых варианта:

| Вариант | Точка входа | Память | Агент / tools |
|---------|-------------|--------|----------------|
| Базовый | `bot.py` | свой `PineconeManager` | OpenAI Chat Completions |
| Haystack | `hay/hay-telegram-bot.py` | `PineconeDocumentStore` | Haystack `Agent` + tools |

Оба используют одни и те же ключи из `.env`. Данные не смешиваются: у Haystack-бота namespace вида `hay_{chat_id}`.

## Возможности

**Общее**
- диалог в Telegram (pyTelegramBotAPI)
- долгосрочная память по косинусному сходству (OpenAI embeddings → Pinecone)
- краткосрочный контекст последних реплик в процессе

**Haystack-агент дополнительно**
- `memory_search` — поиск по памяти пользователя
- `dog_fact` / `cat_fact` — факты о собаках и кошках
- `dog_image_describe` — случайная картинка собаки + описание породы (OpenAI Vision), фото уходит в чат
- `get_weather` — погода по городу (Open-Meteo)
- `convert_currency` — конвертация валют (Frankfurter / ECB)

В Pinecone у Haystack-бота сохраняются **только тексты сообщений пользователя**.

## Требования

- Python 3.11+
- аккаунт [Pinecone](https://www.pinecone.io/) и индекс с **dimension=1536**, metric **cosine** (модель `text-embedding-3-small`)
- ключ OpenAI (или совместимый proxy через `OPENAI_BASE_URL`)
- токен Telegram-бота от [@BotFather](https://t.me/BotFather)

## Установка

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Создайте файл `.env` в корне проекта:

```env
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=          # опционально, например proxy
CHAT_MODEL=gpt-4o-mini    # опционально

PINECONE_API_KEY=pcsk_...
PINECONE_INDEX_NAME=your-index-name

TG_TOKEN=123456:ABC...
```

## Запуск

Базовый бот:

```powershell
python bot.py
```

Haystack-бот:

```powershell
python hay\hay-telegram-bot.py
```

Запускайте **только один** процесс на один `TG_TOKEN` одновременно.

### Команды в Telegram

- `/start` / `/help` — приветствие и подсказки
- `/reset` — очистить краткосрочную память текущего чата (Pinecone не трогается)

### Примеры для Haystack-бота

- «Меня зовут Юлия» → позже: «Как меня зовут?»
- «Расскажи факт о собаках / кошках»
- «Покажи случайную собаку»
- «Какая погода в Москве?»
- «Сколько будет 100 USD в EUR?»

> Курсы Frankfurter основаны на ECB: не все валюты доступны (например, RUB часто отсутствует).

## Структура проекта

```
PersonalAssistant/
├── bot.py                 # базовый Telegram-бот
├── pinecone_manager.py    # фасад над Pinecone + embeddings
├── requirements.txt
├── .env                   # секреты
└── hay/
    ├── hay-telegram-bot.py
    ├── agent.py           # Haystack Agent + system prompt
    ├── memory.py          # PineconeDocumentStore
    ├── tools_dogs.py      # dog fact / dog image + vision
    └── tools_extra.py     # cat fact / weather / currency

```

## Зависимости

См. `requirements.txt`:

- `pyTelegramBotAPI`, `openai`, `pinecone`, `python-dotenv`
- `haystack-ai`, `pinecone-haystack`, `httpx` — для варианта в `hay/`

## Примечания

- Индекс Pinecone должен совпадать по размерности с embeddings (1536 для `text-embedding-3-small`).
- Внешние API фактов, погоды и валют **не требуют** отдельных ключей.
- При сбое записи в Pinecone бот всё равно отвечает пользователю (память best-effort).

"""Внешние инструменты: факты о кошках, погода, конвертер валют."""

import logging
from typing import Annotated

import httpx
from haystack.tools import create_tool_from_function

logger = logging.getLogger(__name__)

CAT_FACT_URL = "https://catfact.ninja/fact"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
CURRENCY_URL = "https://api.frankfurter.dev/v1/latest"

WEATHER_CODE_RU = {
    0: "ясно",
    1: "преимущественно ясно",
    2: "переменная облачность",
    3: "пасмурно",
    45: "туман",
    48: "изморозь",
    51: "лёгкая морось",
    53: "морось",
    55: "сильная морось",
    61: "небольшой дождь",
    63: "дождь",
    65: "сильный дождь",
    71: "небольшой снег",
    73: "снег",
    75: "сильный снег",
    80: "ливень",
    81: "ливень",
    82: "сильный ливень",
    95: "гроза",
    96: "гроза с градом",
    99: "гроза с сильным градом",
}


def fetch_cat_fact() -> str:
    """Случайный факт о кошках с catfact.ninja."""
    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            response = client.get(CAT_FACT_URL)
            response.raise_for_status()
            fact = (response.json() or {}).get("fact", "").strip()
        return fact or "Факт о кошках пришёл пустым."
    except Exception as exc:
        logger.exception("cat_fact failed")
        return f"Ошибка при запросе факта о кошках: {exc}"


def fetch_weather(city: str) -> str:
    """Текущая погода по названию города через Open-Meteo (геокодинг + forecast)."""
    city = (city or "").strip()
    if not city:
        return "Укажи город, например: Москва или London."

    try:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            geo = client.get(
                GEOCODE_URL,
                params={"name": city, "count": 1, "language": "ru", "format": "json"},
            )
            geo.raise_for_status()
            results = (geo.json() or {}).get("results") or []
            if not results:
                return f"Не нашёл город «{city}». Уточни название."

            place = results[0]
            lat = place["latitude"]
            lon = place["longitude"]
            label = place.get("name") or city
            country = place.get("country") or ""
            admin = place.get("admin1") or ""
            where = ", ".join(part for part in (label, admin, country) if part)

            weather = client.get(
                WEATHER_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": (
                        "temperature_2m,relative_humidity_2m,apparent_temperature,"
                        "weather_code,wind_speed_10m"
                    ),
                    "timezone": "auto",
                    "wind_speed_unit": "ms",
                },
            )
            weather.raise_for_status()
            current = (weather.json() or {}).get("current") or {}

        code = current.get("weather_code")
        condition = WEATHER_CODE_RU.get(code, f"код погоды {code}")
        temp = current.get("temperature_2m")
        feels = current.get("apparent_temperature")
        humidity = current.get("relative_humidity_2m")
        wind = current.get("wind_speed_10m")
        observed = current.get("time")

        return (
            f"Погода: {where}\n"
            f"Состояние: {condition}\n"
            f"Температура: {temp} °C (ощущается как {feels} °C)\n"
            f"Влажность: {humidity}%\n"
            f"Ветер: {wind} м/с\n"
            f"Время наблюдения: {observed}\n"
            "Источник: Open-Meteo."
        )
    except Exception as exc:
        logger.exception("get_weather failed")
        return f"Ошибка при запросе погоды: {exc}"


def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Конвертация валют по курсу ECB через Frankfurter API."""
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        return "Сумма должна быть числом, например 100."

    src = (from_currency or "").strip().upper()
    dst = (to_currency or "").strip().upper()
    if len(src) != 3 or len(dst) != 3:
        return "Используй коды валют ISO 4217 из 3 букв, например USD, EUR, RUB."

    if amount < 0:
        return "Сумма не может быть отрицательной."

    if src == dst:
        return f"{amount:g} {src} = {amount:g} {dst}"

    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            response = client.get(
                CURRENCY_URL,
                params={"amount": amount, "from": src, "to": dst},
            )
            if response.status_code >= 400:
                return (
                    f"Не удалось конвертировать {src} → {dst}. "
                    "Проверь коды валют (Frankfurter опирается на курсы ECB; "
                    "не все пары доступны, например RUB может отсутствовать)."
                )
            payload = response.json() or {}

        rates = payload.get("rates") or {}
        if dst not in rates:
            return f"Курс для {dst} не найден."

        converted = rates[dst]
        date = payload.get("date") or "н/д"
        return (
            f"{amount:g} {src} = {converted:g} {dst}\n"
            f"Дата курса: {date}\n"
            "Источник: Frankfurter (ECB)."
        )
    except Exception as exc:
        logger.exception("convert_currency failed")
        return f"Ошибка при конвертации валют: {exc}"


def build_extra_tools():
    """Haystack tools: кошки, погода, валюты."""

    def cat_fact() -> str:
        """Получить случайный интересный факт о кошках из внешнего API."""
        return fetch_cat_fact()

    def get_weather(
        city: Annotated[str, "Название города, например Москва, Berlin, New York"],
    ) -> str:
        """Узнать текущую погоду в указанном городе.

        Используй, когда пользователь спрашивает про погоду, температуру,
        дождь, ветер или прогноз на сейчас в конкретном месте.
        """
        return fetch_weather(city)

    def convert_currency_tool(
        amount: Annotated[float, "Сумма для конвертации, например 100"],
        from_currency: Annotated[str, "Исходная валюта ISO 4217, например USD"],
        to_currency: Annotated[str, "Целевая валюта ISO 4217, например EUR"],
    ) -> str:
        """Конвертировать сумму из одной валюты в другую по актуальному курсу.

        Используй для вопросов вроде «сколько будет 50 евро в долларах».
        """
        return convert_currency(amount, from_currency, to_currency)

    return [
        create_tool_from_function(cat_fact),
        create_tool_from_function(get_weather),
        create_tool_from_function(
            convert_currency_tool,
            name="convert_currency",
            description=(
                "Конвертировать сумму из одной валюты в другую по актуальному курсу ECB. "
                "Параметры: amount, from_currency, to_currency (коды ISO 4217)."
            ),
        ),
    ]

"""Модуль конфигурации проекта.

Загружает переменные окружения из файла .env (через python-dotenv)
и предоставляет их в виде констант модуля.

Обязательные переменные:
    PROXYAPI_KEY: ключ API от ProxyAPI (OpenAI-совместимый эндпоинт).
    PINECONE_API_KEY: ключ API от Pinecone.
    PINECONE_INDEX_NAME: имя индекса в Pinecone.
    PINECONE_HOST: host индекса Pinecone.
    OPENAI_BASE_URL: базовый URL OpenAI-совместимого API.
    EMBEDDING_MODEL: модель генерации эмбеддингов.
    TELEGRAM_BOT_TOKEN: токен Telegram-бота.

Пример заполнения — в файле .env.example.
"""

import os

from dotenv import load_dotenv

# Загружаем переменные из .env в окружение процесса
load_dotenv()

# Ключ API от ProxyAPI (OpenAI-совместимый эндпоинт)
PROXYAPI_KEY: str | None = os.getenv("PROXYAPI_KEY")
# Ключ API от Pinecone
PINECONE_API_KEY: str | None = os.getenv("PINECONE_API_KEY")
# Имя индекса в Pinecone
PINECONE_INDEX_NAME: str | None = os.getenv("PINECONE_INDEX_NAME")
# Host индекса Pinecone
PINECONE_HOST: str | None = os.getenv("PINECONE_HOST")
# Базовый URL OpenAI-совместимого API (ProxyAPI)
OPENAI_BASE_URL: str | None = os.getenv("OPENAI_BASE_URL")
# Модель генерации эмбеддингов
EMBEDDING_MODEL: str | None = os.getenv("EMBEDDING_MODEL")
# Токен Telegram-бота
TELEGRAM_BOT_TOKEN: str | None = os.getenv("TELEGRAM_BOT_TOKEN")
# Модель генерации ответов (чат-модель)
CHAT_MODEL: str | None = os.getenv("CHAT_MODEL")

# Имена обязательных переменных окружения
REQUIRED_ENV_VARS = (
    "PROXYAPI_KEY",
    "PINECONE_API_KEY",
    "PINECONE_INDEX_NAME",
    "PINECONE_HOST",
    "OPENAI_BASE_URL",
    "EMBEDDING_MODEL",
    "TELEGRAM_BOT_TOKEN",
    "CHAT_MODEL",
)


def validate_config() -> None:
    """Проверяет наличие всех обязательных переменных окружения.

    Raises:
        RuntimeError: Если какая-либо из обязательных переменных
            не задана или пуста. Сообщение содержит имя отсутствующей
            переменной и подсказку по её заполнению.
    """
    missing = [name for name in REQUIRED_ENV_VARS if not os.getenv(name)]
    if missing:
        error_message = (
            "Не заданы обязательные переменные окружения: "
            f"{', '.join(missing)}. "
            "Скопируйте .env.example в .env и заполните значения."
        )
        raise RuntimeError(error_message)


if __name__ == "__main__":
    # Ручная проверка конфигурации: python config.py
    try:
        validate_config()
    except RuntimeError as exc:
        print(f"Ошибка конфигурации: {exc}")
        raise SystemExit(1) from exc
    print("Конфигурация корректна: все обязательные переменные заданы.")
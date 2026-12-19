"""Тестовый скрипт генерации эмбеддинга через ProxyAPI.

Использует модуль конфигурации config.py (переменные из .env).
"""

from openai import OpenAI

from config import EMBEDDING_MODEL, OPENAI_BASE_URL, PROXYAPI_KEY

# Текст для проверки генерации эмбеддинга
TEST_TEXT = "Пицца Пепперони"

client = OpenAI(
    base_url=OPENAI_BASE_URL,
    api_key=PROXYAPI_KEY
)

response = client.embeddings.create(
    input=TEST_TEXT,
    model=EMBEDDING_MODEL
)

embedding = response.data[0].embedding
print(embedding)
print(len(embedding))
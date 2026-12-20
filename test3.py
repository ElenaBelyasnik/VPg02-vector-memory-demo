"""Демонстрация семантического поиска в Pinecone.

Скрипт выполняет поиск похожего вектора для текстового запроса,
выводит результаты из индекса "nemo" в консоль и сохраняет их в test3.json.
"""

import json

from openai import OpenAI

from config import EMBEDDING_MODEL, OPENAI_BASE_URL, PROXYAPI_KEY
from pine import PineconeClient


def get_embedding(text: str) -> list[float]:
    """Возвращает эмбеддинг текста через ProxyAPI.

    Args:
        text: Текст, для которого строится вектор.

    Returns:
        list[float]: Вектор эмбеддинга.

    Raises:
        RuntimeError: Если EMBEDDING_MODEL не задан или запрос к API завершился ошибкой.
    """
    if EMBEDDING_MODEL is None:
        raise RuntimeError("Переменная окружения EMBEDDING_MODEL не задана (проверьте файл .env)")
    
    client = OpenAI(base_url=OPENAI_BASE_URL, api_key=PROXYAPI_KEY)
    response = client.embeddings.create(input=text, model=EMBEDDING_MODEL)
    return response.data[0].embedding


def main() -> None:
    """Выполняет семантический поиск и выводит результаты."""
    # Создаём клиент Pinecone
    pinecone_client = PineconeClient()

    # Подключаемся к индексу "nemo" с размерностью 1536 (для text-embedding-3-small)
    pinecone_client.connect_to_index("nemo", dimension=1536)

    # Выполняем поиск по вектору запроса
    query_text = "Какой автомобиль стал символом эпохи хиппи?"
    query_vector = get_embedding(query_text)
    
    # Ищем 10 похожих векторов
    data = pinecone_client.search_vectors(query_vector, top_k=10)
    
    # Выводим результаты для визуальной проверки
    print(f"Запрос: {query_text}\n")
    print(f"Найдено {len(data)} похожих векторов:\n")
    
    for i, item in enumerate(data, 1):
        print(f"{i}. ID: {item['id']}")
        print(f"   Score: {item['score']:.4f}")
        if item['metadata']:
            print(f"   Category: {item['metadata'].get('category', 'N/A')}")
            print(f"   Text: {item['metadata'].get('text', 'N/A')[:80]}...")
        print()

    # Сохраняем результаты в JSON для детального просмотра
    result = {
        "query": query_text,
        "found": len(data),
        "results": [
            {
                "id": item["id"],
                "score": item["score"],
                "metadata": item.get("metadata"),
            }
            for item in data
        ],
    }
    with open("test3.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("Результаты сохранены в test3.json")


if __name__ == "__main__":
    main()
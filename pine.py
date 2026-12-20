"""Клиент для работы с Pinecone — векторной базой данных проекта.

Предоставляет класс PineconeClient: подключение к индексу (или его создание),
запись векторов, поиск похожих, чтение по ID, удаление и статистику.

Ключ API загружается из переменной окружения PINECONE_API_KEY (файл .env).
Имя индекса загружается из PINECONE_INDEX_NAME (файл .env).
"""

import os
from typing import Any

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec, VectorType

# Параметры создаваемого индекса (Serverless, AWS us-east-1)
CLOUD = "aws"
REGION = "us-east-1"
METRIC = "cosine"
DIMENSION = 1536  # Для text-embedding-3-small


class PineconeClient:
    """Клиент для работы с одним индексом Pinecone.

    Attributes:
        index_name: Имя индекса.
        dimension: Размерность векторов индекса.
        index: Объект индекса Pinecone (None до вызова connect_to_index).
    """

    def __init__(self) -> None:
        """Инициализирует клиент и загружает ключ API из .env.

        Raises:
            RuntimeError: Если не задан PINECONE_API_KEY.
        """
        self.index_name: str | None = None
        self.dimension: int | None = None
        self.index: Any = None

        load_dotenv()
        self.api_key = os.getenv("PINECONE_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "Переменная окружения PINECONE_API_KEY не задана "
                "(проверьте файл .env)"
            )

        # Имя индекса из .env
        self.index_name = os.getenv("PINECONE_INDEX_NAME", "nemo")

        try:
            self.pc = Pinecone(api_key=self.api_key)
        except Exception as exc:
            raise RuntimeError(
                f"Не удалось создать клиент Pinecone: {exc}"
            ) from exc

    def connect_to_index(self, index_name: str | None = None, dimension: int | None = None) -> Any:
        """Подключается к индексу или создаёт его, если он не существует.

        Args:
            index_name: Имя индекса (если None, используется из .env).
            dimension: Размерность векторов (если None, используется 1536).

        Returns:
            Объект подключённого индекса Pinecone.

        Raises:
            RuntimeError: Если не удалось получить список индексов,
                создать индекс или подключиться к нему.
        """
        self.index_name = index_name or self.index_name
        self.dimension = dimension or DIMENSION

        # На всякий случай проверяем, что имя индекса задано
        if not self.index_name:
            raise RuntimeError(
                "Не задано имя индекса: укажите PINECONE_INDEX_NAME в .env "
                "или передайте index_name."
            )

        try:
            existing_names = [idx.name for idx in self.pc.list_indexes()]
        except Exception as exc:
            raise RuntimeError(
                f"Не удалось получить список индексов: {exc}"
            ) from exc

        try:
            if self.index_name not in existing_names:
                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric=METRIC,
                    spec=ServerlessSpec(cloud=CLOUD, region=REGION),
                    vector_type=VectorType.DENSE,
                )
            self.index = self.pc.Index(self.index_name)
        except Exception as exc:
            raise RuntimeError(
                f"Не удалось создать/подключить индекс '{self.index_name}': {exc}"
            ) from exc

        return self.index

    def upsert_vectors(self, vectors: list[dict[str, Any]]) -> dict[str, Any]:
        """Записывает или обновляет векторы в индексе.

        Args:
            vectors: Список словарей вида
                {"id": str, "values": list[float], "metadata": dict}.

        Returns:
            Словарь с результатом операции: {"status": "success" или "error",
            "success_count": int, "error_count": int}.

        Raises:
            RuntimeError: Если клиент не подключён или операция не удалась.
        """
        if self.index is None:
            raise RuntimeError(
                "Индекс не подключён. Сначала вызовите connect_to_index()."
            )
        try:
            result = self.index.upsert(vectors=vectors)
            return {
                "status": "error" if result.has_errors else "success",
                "success_count": result.success_count,
                "error_count": result.error_count,
            }
        except Exception as exc:
            raise RuntimeError(f"Ошибка записи векторов: {exc}") from exc

    def search_vectors(
        self,
        vector: list[float],
        top_k: int = 10,
        include_metadata: bool = True,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Ищет наиболее похожие на вектор запроса векторы.

        Args:
            vector: Вектор запроса.
            top_k: Количество ближайших соседей (по умолчанию 10).
            include_metadata: Включать ли метаданные в результат.
            metadata_filter: Фильтр по метаданным (опционально).

        Returns:
            Список найденных совпадений с полями id, score, values
            и metadata.

        Raises:
            RuntimeError: Если клиент не подключён или запрос не удался.
        """
        if self.index is None:
            raise RuntimeError(
                "Индекс не подключён. Сначала вызовите connect_to_index()."
            )
        try:
            result = self.index.query(
                vector=vector,
                top_k=top_k,
                include_metadata=include_metadata,
                include_values=True,
                filter=metadata_filter,
            )
            matches = result.matches if hasattr(result, "matches") else []
            return [
                {
                    "id": m.id,
                    "score": m.score,
                    "values": getattr(m, "values", None),
                    "metadata": getattr(m, "metadata", None),
                }
                for m in matches
            ]
        except Exception as exc:
            raise RuntimeError(f"Ошибка поиска векторов: {exc}") from exc

    def get_vector_by_id(self, vector_id: str) -> Any:
        """Читает вектор и его метаданные по конкретному ID.

        Args:
            vector_id: Идентификатор вектора.

        Returns:
            Результат fetch (содержит vectors — словарь с найденными
            данными).

        Raises:
            RuntimeError: Если клиент не подключён или запрос не удался.
        """
        if self.index is None:
            raise RuntimeError(
                "Индекс не подключён. Сначала вызовите connect_to_index()."
            )
        try:
            return self.index.fetch(ids=[vector_id])
        except Exception as exc:
            raise RuntimeError(
                f"Ошибка чтения вектора с id='{vector_id}': {exc}"
            ) from exc

    def delete_vector(self, vector_id: str) -> Any:
        """Удаляет один вектор по его ID.

        Args:
            vector_id: Идентификатор удаляемого вектора.

        Returns:
            Результат операции удаления Pinecone.

        Raises:
            RuntimeError: Если клиент не подключён или удаление не удалось.
        """
        if self.index is None:
            raise RuntimeError(
                "Индекс не подключён. Сначала вызовите connect_to_index()."
            )
        try:
            return self.index.delete(ids=[vector_id])
        except Exception as exc:
            raise RuntimeError(
                f"Ошибка удаления вектора с id='{vector_id}': {exc}"
            ) from exc

    def clear_index(self) -> Any:
        """Очищает индекс, удаляя все векторы.

        Returns:
            Результат операции удаления Pinecone.

        Raises:
            RuntimeError: Если клиент не подключён или очистка не удалась.
        """
        if self.index is None:
            raise RuntimeError(
                "Индекс не подключён. Сначала вызовите connect_to_index()."
            )
        try:
            return self.index.delete(delete_all=True)
        except Exception as exc:
            raise RuntimeError(f"Ошибка очистки индекса: {exc}") from exc

    def get_index_stats(self) -> Any:
        """Возвращает статистику индекса.

        Returns:
            Объект статистики Pinecone (общее количество векторов,
            размерность, заполненность namespaces и т. п.).

        Raises:
            RuntimeError: Если клиент не подключён или запрос не удался.
        """
        if self.index is None:
            raise RuntimeError(
                "Индекс не подключён. Сначала вызовите connect_to_index()."
            )
        try:
            return self.index.describe_index_stats()
        except Exception as exc:
            raise RuntimeError(f"Ошибка получения статистики индекса: {exc}") from exc


if __name__ == "__main__":
    # Пример использования: подключение к тестовому индексу и проверка операций
    import sys

    try:
        client = PineconeClient()
        client.connect_to_index()
        print(f"Подключение к индексу: {client.index_name}")

        # Два тестовых вектора (vector1 и vector2) с метаданными
        vectors = [
            {
                "id": "vector1",
                "values": [0.1] * 1536,
                "metadata": {"category": "pizza", "text": "Пицца Пепперони"},
            },
            {
                "id": "vector2",
                "values": [0.2] * 1536,
                "metadata": {"category": "pizza", "text": "Пицца Маргарита"},
            },
        ]
        result = client.upsert_vectors(vectors)
        print(f"Выполнен upsert: {result}")

        # Поиск похожих векторов по вектору vector1
        results = client.search_vectors(vector=[0.1] * 1536, top_k=3)
        print(f"Найдено {len(results)} похожих векторов")
        if not results:
            print("Похожих векторов не найдено (индекс мог ещё не обновиться)")
        for item in results:
            print(
                "  id={id} score={score:.4f} metadata={metadata}".format(**item)
            )

        print("Вектор по id vector1:", client.get_vector_by_id("vector1"))
        stats = client.get_index_stats()
        print(f"Статистика индекса: {stats.total_vector_count} векторов")
    except RuntimeError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(1)
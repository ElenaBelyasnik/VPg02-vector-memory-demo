"""Умный Telegram-бот с векторной памятью на Pinecone.

Логика:
- текст сообщения превращается в эмбеддинг через ProxyAPI;
- в Pinecone (индекс nemo) ищутся топ-10 похожих воспоминаний;
- топ-5 совпадений добавляются в системный промпт как контекст;
- ответ генерируется чат-моделью (CHAT_MODEL);
- важные сообщения (по ключевым словам или длинные) автоматически
  сохраняются в память с привязкой к user_id;
- команда /save_memory сохраняет сообщение вручную.

Запуск: python bot.py
"""

import logging
import sys
from typing import Any, Dict, List, Optional

from openai import OpenAI
from telegram import Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from config import (
    CHAT_MODEL,
    EMBEDDING_MODEL,
    OPENAI_BASE_URL,
    PINECONE_INDEX_NAME,
    PROXYAPI_KEY,
    TELEGRAM_BOT_TOKEN,
    validate_config,
)
from pine import PineconeClient

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Убираем HTTP-логи от библиотек (Telegram API, httpx)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logging.getLogger("apscheduler").setLevel(logging.WARNING)

SYSTEM_PROMPT = (
    "Ты — умный помощник по имени Немо. Ты запоминаешь полезные факты "
    "и используешь воспоминания из своей памяти, чтобы давать точные ответы."
)

# Ключевые слова для простой эвристики определения важности сообщения
IMPORTANT_KEYWORDS = [
    "запомни", "помни", "важно", "не забудь", "запиши",
    "мой", "меня зовут", "я живу", "моя работа", "мой номер",
    "люблю", "нравится", "предпочитаю", "обычно", "всегда",
]


class SmartTelegramBot:
    """Telegram-бот с векторной памятью Pinecone."""

    def __init__(self) -> None:
        if not CHAT_MODEL:
            raise RuntimeError(
                "Переменная окружения CHAT_MODEL не задана (проверьте файл .env)"
            )
        self.chat_model = CHAT_MODEL

        # Клиент ProxyAPI для эмбеддингов и генерации ответов
        self.openai_client = OpenAI(
            base_url=OPENAI_BASE_URL,
            api_key=PROXYAPI_KEY,
        )

        # Клиент Pinecone и подключение к индексу
        self.pinecone_client = PineconeClient()
        self.pinecone_client.connect_to_index(
            PINECONE_INDEX_NAME or "nemo", dimension=1536
        )

    def get_embedding(self, text: str) -> list[float]:
        """Возвращает эмбеддинг текста через ProxyAPI."""
        if EMBEDDING_MODEL is None:
            raise RuntimeError(
                "Переменная окружения EMBEDDING_MODEL не задана (проверьте файл .env)"
            )
        response = self.openai_client.embeddings.create(
            input=text, model=EMBEDDING_MODEL
        )
        return response.data[0].embedding

    def _get_relevant_memories(
        self, query: str, user_id: int, top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Ищет релевантные воспоминания по смыслу в индексе Pinecone."""
        logger.info("[_get_relevant_memories] запрос: %r", query)
        try:
            query_embedding = self.get_embedding(query)
            logger.info(
                "[_get_relevant_memories] -> get_embedding: готов вектор (%d значений)",
                len(query_embedding),
            )
            memories = self.pinecone_client.search_vectors(
                query_embedding,
                top_k=top_k,
                include_metadata=True,
            )
            logger.info(
                "[_get_relevant_memories] -> search_vectors: найдено %d воспоминаний",
                len(memories),
            )
            return memories
        except Exception as e:
            logger.error("Ошибка поиска воспоминаний: %s", e)
            return []

    def generate_response(
        self, user_message: str, memories: List[Dict[str, Any]]
    ) -> str:
        """Генерирует ответ модели с учётом найденных воспоминаний."""
        try:
            # Подготавливаем контекст из воспоминаний (топ-5)
            context = ""
            if memories:
                context = "Релевантные воспоминания:\n"
                for i, memory in enumerate(memories[:5], 1):
                    metadata = memory.get("metadata", {}) or {}
                    text = metadata.get("text", "")
                    score = memory.get("score", 0)
                    context += f"{i}. {text} (релевантность: {score:.2f})\n"
                context += "\n"

            logger.info("Релевантные воспоминания:\n%s", context)

            user_prompt = (
                f"{context}Вопрос пользователя (ответь по-русски): {user_message}"
            )

            response = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_completion_tokens=1500,
            )

            content = response.choices[0].message.content
            return content or ""
        except Exception as e:
            logger.error("Ошибка при генерации ответа: %s", e)
            return "Извините, произошла ошибка при генерации ответа."

    def save_memory(
        self, content: str, user_id: int, metadata_extra: Optional[dict] = None
    ) -> bool:
        """Сохраняет воспоминание в Pinecone."""
        try:
            embedding = self.get_embedding(content)
            metadata: Dict[str, Any] = {
                "text": content,
                "user_id": user_id,
                "type": "auto_memory",
            }
            if metadata_extra:
                metadata.update(metadata_extra)

            # Уникальный ID на основе времени и пользователя
            import time

            vector_id = f"memory_{user_id}_{int(time.time() * 1000)}"
            vector = {
                "id": vector_id,
                "values": embedding,
                "metadata": metadata,
            }
            result = self.pinecone_client.upsert_vectors([vector])
            logger.info(
                "[save_memory] -> upsert_vectors: сохранено %s: %s",
                vector_id,
                result,
            )
            return result.get("status") == "success"
        except Exception as e:
            logger.error("Ошибка сохранения воспоминания: %s", e)
            return False

    def _auto_save_memory(
        self, content: str, user_id: int, username: Optional[str] = None
    ) -> bool:
        """Автоматическое сохранение важной информации из сообщения.

        Returns:
            True если воспоминание сохранено, False если не сохранено.
        """
        try:
            content_lower = content.lower()
            is_important = any(
                keyword in content_lower for keyword in IMPORTANT_KEYWORDS
            )
            # Также сохраняем длинные сообщения (могут содержать важную информацию)
            is_long = len(content) > 50

            if not (is_important or is_long):
                return False

            saved = self.save_memory(
                content,
                user_id,
                metadata_extra={"type": "auto_memory", "importance": "high"},
            )
            if saved:
                logger.info(
                    "Успешно записано 1 вектор(ов) для пользователя %s",
                    user_id,
                )
            else:
                logger.warning(
                    "Не удалось автоматически сохранить воспоминание для пользователя %s",
                    user_id,
                )
            return saved
        except Exception as e:
            logger.error("Ошибка автосохранения: %s", e)
            return False


bot = SmartTelegramBot()


async def start_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Обработчик команды /start."""
    if update.message is None:
        return
    await update.message.reply_text(
        "Привет! Я Немо — умный помощник с векторной памятью. "
        "Расскажи мне о себе или задай вопрос — я запомню важное и буду "
        "использовать это в ответах.\n\n"
        "Команды: /help, /save_memory <текст> — сохранить вручную."
    )


async def help_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Обработчик команды /help."""
    if update.message is None:
        return
    await update.message.reply_text(
        "Я помню полезные факты и ищу их по смыслу в Pinecone.\n"
        "• Просто напиши вопрос — перед ответом я ищу топ-10 воспоминаний.\n"
        "• Важные факты сохраняю автоматически (слова «запомни», «важно» и т.п.).\n"
        "• /save_memory <текст> — сохранить воспоминание вручную.\n"
    )


async def save_memory_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Обработчик команды /save_memory: сохраняет текст вручную."""
    message = update.message
    if message is None or message.from_user is None or message.text is None:
        return
    content = message.text.partition(" ")[2].strip()
    if not content:
        await message.reply_text("Использование: /save_memory <текст>")
        return

    import asyncio

    logger.info("[save_memory_handler] сохранение вручную: %r", content)
    saved = await asyncio.to_thread(bot.save_memory, content, message.from_user.id)
    if saved:
        await message.reply_text("Запомнил!")
    else:
        await message.reply_text("Не удалось сохранить воспоминание.")


async def message_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Обработчик текстовых сообщений."""
    message = update.message
    if message is None or message.text is None or message.from_user is None:
        return

    user_text = message.text
    user_id = message.from_user.id
    username = message.from_user.username

    import asyncio

    logger.info("Вопрос пользователя %s: %s", user_id, user_text)
    try:
        # Автосохранение важной информации — сразу после вопроса пользователя
        logger.info("[message_handler] -> _auto_save_memory")
        saved = await asyncio.to_thread(
            bot._auto_save_memory, user_text, user_id, username
        )
        if saved:
            logger.info("✓ Воспоминание сохранено в векторную базу")

        # Ищем релевантные воспоминания
        memories = await asyncio.to_thread(
            bot._get_relevant_memories, user_text, user_id
        )
        # Генерируем ответ
        answer = await asyncio.to_thread(
            bot.generate_response, user_text, memories
        )
        await message.reply_text(answer)
    except Exception as e:
        logger.exception("Ошибка обработки сообщения: %s", e)
        await message.reply_text(
            "Произошла ошибка при обработке запроса. Попробуйте позже."
        )


def main() -> None:
    """Запуск бота с повтором при сетевом сбое."""
    import time

    validate_config()
    if not TELEGRAM_BOT_TOKEN:
        logger.error("TELEGRAM_BOT_TOKEN не задан")
        sys.exit(1)

    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        application: Application = (
            ApplicationBuilder()
            .token(TELEGRAM_BOT_TOKEN)
            .connect_timeout(30)
            .read_timeout(30)
            .build()
        )
        application.add_handler(CommandHandler("start", start_handler))
        application.add_handler(CommandHandler("help", help_handler))
        application.add_handler(
            CommandHandler("save_memory", save_memory_handler)
        )
        application.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, message_handler)
        )
        logger.info(
            "Попытка запуска бота %d/%d, модель: %s",
            attempt,
            max_attempts,
            bot.chat_model,
        )
        try:
            application.run_polling()
            # run_polling() возвращается только при штатной остановке
            break
        except Exception as e:
            logger.error(
                "Попытка %d/%d не удалась: %s", attempt, max_attempts, e
            )
            if attempt < max_attempts:
                logger.info("Повтор через 5 секунд...")
                time.sleep(5)
            else:
                logger.error("Бот не смог запуститься после %d попыток", max_attempts)
                sys.exit(1)


if __name__ == "__main__":
    main()

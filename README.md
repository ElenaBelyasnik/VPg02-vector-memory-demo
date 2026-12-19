# VPg02 — Vector Memory Demo

## Цель

Демонстрационная задача: работа с векторной памятью на базе Pinecone.
На текущем шаге проверяется генерация эмбеддингов через ProxyAPI
(OpenAI-совместимый API) моделью `text-embedding-3-small`.

## Стек технологий

- Python 3.11
- [Pinecone](https://www.pinecone.io/) — векторная база данных (`pinecone-client`)
- [ProxyAPI](https://proxyapi.ru) — доступ к моделям эмбеддингов (`openai`)
- `python-dotenv` — загрузка переменных окружения из `.env`

## Структура проекта

```
VPg02-vector-memory-demo/
├── .env.example        # пример переменных окружения
├── requirements.txt    # зависимости проекта
├── test.py             # тест генерации эмбеддингов через ProxyAPI
├── README.md           # описание проекта
├── ProgressOfWork.md   # журнал хода работ
└── Drafts/             # черновые материалы (промпты, скриншоты)
```

## Настройка

1. Установите Python 3.11 и создайте виртуальное окружение:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Установите зависимости:

   ```powershell
   pip install -r requirements.txt
   ```

3. Скопируйте `.env.example` в `.env` и заполните ключи (см. раздел
   «Переменные окружения» ниже).

   ```powershell
   Copy-Item .env.example .env
   ```

## Переменные окружения

Все переменные описаны в `.env.example` и загружаются модулем `config.py`:

| Переменная            | Обязательная | Назначение                                             |
|-----------------------|--------------|--------------------------------------------------------|
| `PROXYAPI_KEY`        | да           | Ключ API от ProxyAPI (OpenAI-совместимый эндпоинт)     |
| `PINECONE_API_KEY`    | да           | Ключ API от Pinecone                                   |
| `PINECONE_INDEX_NAME` | да           | Имя индекса в Pinecone (по умолчанию `nemo`)           |
| `PINECONE_HOST`       | да           | Host индекса Pinecone                                  |
| `OPENAI_BASE_URL`     | да           | Базовый URL OpenAI-совместимого API (ProxyAPI)         |
| `EMBEDDING_MODEL`     | да           | Модель генерации эмбеддингов (`text-embedding-3-small`) |
| `TELEGRAM_BOT_TOKEN`  | да           | Токен Telegram-бота                                    |

Проверить полноту конфигурации можно командой:

```powershell
python config.py
```

## Запуск тестового скрипта

```powershell
python test.py
```

Скрипт отправит текст «Пицца Пепперони» в модель `text-embedding-3-small`
через ProxyAPI и выведет полученный вектор эмбеддинга и его длину (1536).
Параметры берутся из модуля `config.py` (переменные `.env`).
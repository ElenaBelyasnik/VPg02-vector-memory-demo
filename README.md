# VPg02 — Vector Memory Demo

## Цель

Демонстрационная задача: работа с векторной памятью на базе Pinecone.
Генерация эмбеддингов через ProxyAPI (OpenAI-совместимый API) моделью
`text-embedding-3-small` и сохранение/поиск векторов в индексе Pinecone.

## Стек технологий

- Python 3.11
- [Pinecone](https://www.pinecone.io/) — векторная база данных (`pinecone`)
- [ProxyAPI](https://proxyapi.ru) — доступ к моделям эмбеддингов (`openai`)
- `python-dotenv` — загрузка переменных окружения из `.env`

## Структура проекта

```
VPg02-vector-memory-demo/
├── .env.example        # пример переменных окружения
├── .gitignore          # игнорируемые файлы (.env, venv/, Drafts/)
├── requirements.txt    # зависимости проекта
├── config.py           # модуль конфигурации (загрузка .env)
├── pine.py             # клиент Pinecone (класс PineconeClient)
├── test.py             # тест генерации эмбеддинга через ProxyAPI
├── test2.py            # загрузка 100 фактов в Pinecone
├── README.md           # описание проекта
└── ProgressOfWork.md   # журнал хода работ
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

## Запуск

### Тест генерации эмбеддинга

```powershell
python test.py
```

Скрипт отправит текст «Пицца Пепперони» в модель `text-embedding-3-small`
через ProxyAPI и выведет полученный вектор эмбеддинга и его длину (1536).
Параметры берутся из модуля `config.py` (переменные `.env`).

### Загрузка фактов в Pinecone

```powershell
python test2.py
```

Скрипт получает эмбеддинги для 100 фраз (50 фактов про Nissan Juke и
50 про Volkswagen Beetle) и записывает их в индекс Pinecone
(имя индекса — из `PINECONE_INDEX_NAME` в `.env`). Индекс создаётся
автоматически, если его нет: dense vector, размерность 1536, метрика
cosine, Serverless (AWS, us-east-1).

### Демонстрация клиента Pinecone

```powershell
python pine.py
```

Записывает два тестовых вектора, выполняет поиск похожих, читает вектор
по ID и выводит статистику индекса.
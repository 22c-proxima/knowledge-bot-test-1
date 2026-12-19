# shared

Общие контракты и инфраструктура, без отдельного процесса.

| Файл | Ответственность |
| --- | --- |
| `contracts.py` | Pydantic DTO и Protocol источника |
| `config.py` | Типизированные настройки YAML/env, дефолты, выбор DSN |
| `db.py` | Асинхронный PG pool, очередь, lease, heartbeat, backoff |
| `llm.py` | OpenAI-совместимые embeddings/chat, structured JSON, usage, optional rerank |
| `qdrant_schema.py` | Коллекции, sparse-векторы, payload, гибридный Query API |
| `prompts.py` | Обязательные Markdown-ресурсы сервисов, кэш на процесс |
| `logging.py` | Настройка стандартного logging |

`load_config()` не загружает `.env` автоматически. В контейнере переменные передаёт Compose;
при локальном запуске нужно явно подготовить окружение. Ключи модели выбираются по
`api_key_env` своей роли, а не жёстко по одному глобальному OpenAI-ключу.

`embedding.dimensions` задаёт локальную схему и проверку векторов.
HTTP-параметр `dimensions=` отправляется только при `send_dimensions_param: true`.
Cosine score не равен RRF rank score: для gate используется абсолютная близость,
а ранговое слияние — для выбора результатов. Реальная cosine может быть отрицательной;
настраиваемый порог ограничен `[0, 1]`.

Эмбеддинги, triage и answer могут иметь разные URL/ключи. Endpoint reranker должен
поддерживать ожидаемый `/rerank` API: OpenAI-совместимый chat сам по себе этого не гарантирует.

[Контракты](../../docs/contracts.md) фиксируют исходный baseline;
[текущее состояние](../../docs/current-state.md) — актуальные ограничения реализации.

Классификация YAML/env/констант и новые операционные лимиты —
[configuration.md](../../docs/configuration.md). Пустые LOG_LEVEL/JSON_LOGS не переопределяют YAML.

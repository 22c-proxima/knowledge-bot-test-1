# Knowledge-Bot — Системные контракты (RU)

- **Версия контракта:** `v1.0`
- **Назначение:** исходный baseline схем и поведения; дополнения реализации — в разделе 7.
- **Статус:** baseline v1.0 с актуализирующими дополнениями, не сертификация production-ready.
- **Английский оригинал (источник истины):** `docs/contracts.md`

> **Актуальность:** при изменениях синхронизируйте код, тесты и документацию. Исполняемые схемы находятся в `migrations/` и `src/shared/contracts.py`. Ограничения текущего PoC описаны в [current-state.md](../current-state.md), новые правила — в [prompts.md](../prompts.md) и разделе 7 ниже.

---

## 1. Технологический базис (Tech Baseline) и структура монорепозитория

Все сервисы ОБЯЗАНЫ соответствовать актуальному стеку конца 2026 года. Использование устаревших/EOL-версий и deprecated-синтаксиса Docker Compose запрещено.

| Слой | Требование | Примечания |
| --- | --- | --- |
| Python | `3.15` (`python:3.15-slim`, `requires-python = ">=3.15"`) | Управление зависимостями строго через `uv` (`uv.lock` коммитится) |
| Docker Compose | Compose Specification / Docker Compose v5 (`compose.yaml`) | **БЕЗ** устаревшего корневого ключа `version:`; используются `name: knowledge-bot`, `profiles:`, `depends_on: {condition: service_healthy}`, `deploy.resources` |
| PostgreSQL | `postgres:19-alpine` | Точка монтирования тома для PG 18+: `/var/lib/postgresql` (НЕ устаревший `/var/lib/postgresql/data`) |
| Qdrant | `qdrant/qdrant:v1.20.3` | Python SDK `qdrant-client>=1.20.0` (Query API + sparse `Modifier.IDF`) |
| Telegram | `aiogram>=3.34.0` | Асинхронные обновления, режим разметки HTML, поддержка Forum Topics (`message_thread_id`) |
| Валидация и конфиг | `pydantic>=2.14.0`, `pydantic-settings>=2.8`, `pyyaml>=6.0` | Строгая типизация моделей и переопределение через переменные окружения |
| Драйвер БД | `psycopg[binary,pool]>=3.2.0` | Асинхронный пул соединений (`AsyncConnectionPool`), нативная поддержка PG 19 |
| LLM / Эмбеддинги | `openai>=1.70` | Единый OpenAI-совместимый async-клиент для облачных API и локальной Ollama (`/v1`) |
| Google Drive | `google-api-python-client`, `google-auth` | Устанавливаются и используются **исключительно** в сервисе `syncer` |

### Целевая структура репозитория

```text
/workspaces/knowledge-bot/
├── compose.yaml
├── config.example.yaml          # Версионируемый несекретный пример
├── config.yaml                  # Локальная конфигурация, вне Git
├── .env.example                 # Шаблон секретов (только плейсхолдеры)
├── pyproject.toml               # Конфигурация uv с изолированными extras на каждый сервис
├── migrations/
│   ├── 001_initial_schema.sql   # DDL всех таблиц и индексов
│   └── 002_roles_and_grants.sh  # Создание 3 ролей PG и матрица GRANT
├── docs/
│   ├── contracts.md             # Английский оригинал контрактов (владелец — Архитектор)
│   ├── decisions.md             # Английский журнал ADR (владелец — Архитектор)
│   └── ru/                      # Синхронная русская версия документации
│       ├── contracts.md         # ЭТОТ ФАЙЛ
│       └── decisions.md
├── src/
│   ├── shared/
│   │   ├── contracts.py         # Общие Pydantic-модели и Protocol (владелец — Архитектор)
│   │   ├── config.py            # Загрузчик config.yaml + env-секретов
│   │   ├── db.py                # Пул psycopg AsyncConnectionPool и очередь index_jobs
│   │   ├── llm.py               # Фабрика клиентов OpenAI / Ollama по ролям
│   │   └── qdrant_schema.py     # Именование коллекций, sparse-токенизатор, гибридный поиск
│   ├── syncer/                  # Сервис 1: загрузка KnowledgeSource -> Postgres
│   ├── indexer/                 # Сервис 2: воркер очереди -> чанкинг -> Qdrant + doc_sections
│   └── tg_bot/                  # Сервис 3: read-only RAG + Fast Path + 5-мин Passive Watcher
└── tests/
```

---

## 2. Матрица изоляции сервисов и секретов

Система разделена на 3 независимых Python-сервиса (`syncer`, `indexer`, `tg-bot`), 2 хранилища (`postgres`, `qdrant`) и опциональный локальный профиль `ollama` (`profiles: ["local-llm"]`). Сервисы НИКОГДА не вызывают друг друга по HTTP — вся координация происходит через PostgreSQL и Qdrant.

| Сервис | Монтируемые секреты и креды | Доступ к PostgreSQL | Доступ к Qdrant | Внешний сетевой egress |
| --- | --- | --- | --- | --- |
| `postgres` | `POSTGRES_PASSWORD`, пароли ролей сервисов | Владелец БД | Нет | Нет (только внутренняя сеть) |
| `qdrant` | `QDRANT_API_KEY` (опциональный внутренний ключ) | Нет | Владелец | Нет (только внутренняя сеть) |
| `syncer` | `POSTGRES_DSN_SYNCER` (`syncer_role`), **креды Google Drive** (`service_account` JSON *или* `oauth2` authorized-user JSON с `refresh_token`), будущие токены краулера | **RW:** `source_documents` (`SELECT, INSERT, UPDATE`), `index_jobs` (`SELECT, INSERT, UPDATE`). **НЕТ доступа** к `doc_sections` и таблицам бота | **Нет** | Только Google Drive API / хосты источников |
| `indexer` | `POSTGRES_DSN_INDEXER` (`indexer_role`), `QDRANT_API_KEY`, `EMBEDDING_API_KEY`, `TRIAGE_API_KEY` (для суммаризации кода) | **R:** `source_documents` (+ точечный `UPDATE (indexed_version, updated_at)`); **RW:** `doc_sections`, `index_jobs`. **НЕТ доступа** к таблицам бота | **RW:** создание коллекции, upsert/delete точек | Эндпоинты Embedding + Summary LLM (или локальная `ollama`) |
| `tg-bot` | `POSTGRES_DSN_BOT` (`bot_role`), `QDRANT_API_KEY`, **`TELEGRAM_BOT_TOKEN`**, `TELEGRAM_SHADOW_CHAT_ID` (опц.), `EMBEDDING_API_KEY`, `TRIAGE_API_KEY`, `ANSWER_API_KEY`, `RERANKER_API_KEY` | **Строго READ-ONLY:** `source_documents`, `doc_sections`; **RW:** `chat_messages`, `pending_questions`, `throttle_state`; **Append-only (`SELECT, INSERT`):** `audit_log`. **НЕТ доступа** к `index_jobs` | **Чтение в коде:** `query_points` / `query_batch_points`; ключ пока общий с indexer | Telegram Bot API + эндпоинты LLM/Embedding (или локальная `ollama`) |
| `ollama` *(опц. профиль)* | Нет | Нет | Нет | Только скачивание моделей (опц.) |

> **Разрыв реализации:** PostgreSQL grants применяются, но Qdrant read-only API-учётка пока не выделена. Колонка egress описывает ожидаемые вызовы, не доменный firewall.

### Целевые инварианты безопасности
1. `tg-bot` НИКОГДА не должен иметь кредов Google Drive, примонтированных директорий с исходниками базы знаний или прав на запись в `source_documents`, `doc_sections` и Qdrant.
2. `syncer` НИКОГДА не должен получать токен Telegram или API-ключи LLM.
3. `indexer` НИКОГДА не должен получать токен Telegram или креды Google Drive.

---

## 3. Схема PostgreSQL DDL и контракт очереди

Целевая СУБД: **PostgreSQL 19** (`postgres:19-alpine`, том данных монтируется в `/var/lib/postgresql`).

### 3.1 Схема DDL (`migrations/001_initial_schema.sql`)

```sql
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Claim-Check хранилище сырых нормализованных документов из источников
CREATE TABLE source_documents (
    doc_id             TEXT PRIMARY KEY,              -- детерминированный ключ: "{source_type}:{external_id}"
    source_type        TEXT NOT NULL
                       CHECK (source_type IN ('gdrive', 'local_md', 'web')),
    external_id        TEXT NOT NULL,
    title              TEXT NOT NULL,
    source_url         TEXT,
    mime_type          TEXT NOT NULL DEFAULT 'text/markdown',
    doc_kind           TEXT NOT NULL
                       CHECK (doc_kind IN ('markdown', 'code')),
    language           TEXT,                          -- например 'python', 'typescript', NULL для markdown
    folder_path        TEXT NOT NULL DEFAULT '',
    content_hash       TEXT NOT NULL,                 -- sha256 hex от нормализованного raw_content
    raw_content        TEXT NOT NULL,
    source_modified_at TIMESTAMPTZ,
    sync_version       BIGINT NOT NULL DEFAULT 1,
    indexed_version    BIGINT NOT NULL DEFAULT 0,
    is_deleted         BOOLEAN NOT NULL DEFAULT FALSE,
    metadata           JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_source_documents_ext UNIQUE (source_type, external_id)
);

CREATE INDEX idx_source_documents_active ON source_documents (source_type, is_deleted);
CREATE INDEX idx_source_documents_updated ON source_documents (updated_at DESC);

-- 2. Родительские секции для Parent-Child RAG (версионируются по doc_version)
CREATE TABLE doc_sections (
    section_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id         TEXT NOT NULL REFERENCES source_documents(doc_id) ON DELETE CASCADE,
    doc_version    BIGINT NOT NULL,
    section_order  INTEGER NOT NULL,
    heading_path   TEXT[] NOT NULL DEFAULT '{}',      -- например {'Architecture','Auth','OAuth2'}
    heading_anchor TEXT,                              -- например headingId из GDoc или slug из Markdown
    section_url    TEXT,                              -- глубокая ссылка на раздел, если можно построить
    content        TEXT NOT NULL,                     -- очищенный текст родительской секции (MD/код)
    code_summary   TEXT,                              -- краткое LLM-описание для doc_kind='code'
    token_count    INTEGER NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_doc_sections_order UNIQUE (doc_id, doc_version, section_order)
);

CREATE INDEX idx_doc_sections_doc_ver ON doc_sections (doc_id, doc_version);

-- 3. Надёжная очередь индексации (FOR UPDATE SKIP LOCKED)
CREATE TABLE index_jobs (
    job_id         BIGSERIAL PRIMARY KEY,
    doc_id         TEXT NOT NULL REFERENCES source_documents(doc_id) ON DELETE CASCADE,
    job_type       TEXT NOT NULL CHECK (job_type IN ('upsert', 'delete')),
    target_version BIGINT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'pending'
                   CHECK (status IN ('pending', 'processing', 'done', 'failed')),
    attempts       INTEGER NOT NULL DEFAULT 0,
    max_attempts   INTEGER NOT NULL DEFAULT 5,
    run_after      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    locked_at      TIMESTAMPTZ,
    locked_by      TEXT,
    last_error     TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Не более одной pending-задачи на doc_id (схлопывает частые правки)
CREATE UNIQUE INDEX uq_index_jobs_pending_doc
    ON index_jobs (doc_id)
    WHERE status = 'pending';

CREATE INDEX idx_index_jobs_claimable
    ON index_jobs (status, run_after, created_at)
    WHERE status IN ('pending', 'processing');

-- 4. Скользящее окно последних сообщений Telegram (с поддержкой Forum Topics)
CREATE TABLE chat_messages (
    id                  BIGSERIAL PRIMARY KEY,
    chat_id             BIGINT NOT NULL,
    thread_id           BIGINT NOT NULL DEFAULT 0,    -- 0, когда message_thread_id IS NULL
    message_id          BIGINT NOT NULL,
    reply_to_message_id BIGINT,
    user_id             BIGINT,
    username            TEXT,
    is_bot              BOOLEAN NOT NULL DEFAULT FALSE,
    text                TEXT NOT NULL,
    is_deleted          BOOLEAN NOT NULL DEFAULT FALSE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_chat_messages_msg UNIQUE (chat_id, message_id)
);

CREATE INDEX idx_chat_messages_window
    ON chat_messages (chat_id, thread_id, created_at DESC);

-- 5. Очередь и стейт-машина 5-минутного пассивного наблюдателя (Passive Watcher)
CREATE TABLE pending_questions (
    id                    BIGSERIAL PRIMARY KEY,
    chat_id               BIGINT NOT NULL,
    thread_id             BIGINT NOT NULL DEFAULT 0,
    trigger_message_id    BIGINT NOT NULL,
    merged_message_ids    BIGINT[] NOT NULL DEFAULT '{}',
    user_id               BIGINT NOT NULL,
    question_text         TEXT NOT NULL,
    status                TEXT NOT NULL DEFAULT 'debouncing'
                          CHECK (status IN (
                              'debouncing',
                              'waiting_human',
                              'judging',
                              'answered',
                              'shadow_logged',
                              'resolved_by_human',
                              'skipped',
                              'deleted',
                              'expired'
                          )),
    top_retrieval_score   REAL,
    retrieved_section_ids UUID[] NOT NULL DEFAULT '{}',
    triage_confidence     REAL,
    triage_reason         TEXT,
    debounce_until        TIMESTAMPTZ NOT NULL,
    due_at                TIMESTAMPTZ NOT NULL,
    expires_at            TIMESTAMPTZ,
    snooze_count          INTEGER NOT NULL DEFAULT 0,
    locked_at             TIMESTAMPTZ,
    resolved_at           TIMESTAMPTZ,
    bot_reply_message_id  BIGINT,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_pending_questions_trigger UNIQUE (chat_id, trigger_message_id)
);

CREATE INDEX idx_pending_questions_debounce
    ON pending_questions (chat_id, thread_id, user_id, debounce_until)
    WHERE status = 'debouncing';

CREATE INDEX idx_pending_questions_due
    ON pending_questions (status, due_at)
    WHERE status IN ('debouncing', 'waiting_human', 'judging');

-- 6. Состояние двойного троттлинга (на чат/топик И на пользователя в чате)
CREATE TABLE throttle_state (
    scope_key       TEXT PRIMARY KEY,                 -- например 'chat:-100123:thread:0' или 'user:42:chat:-100123'
    last_reply_at   TIMESTAMPTZ,
    window_start_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    window_count    INTEGER NOT NULL DEFAULT 0,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. Наблюдаемость, Shadow Mode и журнал принятых решений (append-only)
CREATE TABLE audit_log (
    id                 BIGSERIAL PRIMARY KEY,
    event_type         TEXT NOT NULL CHECK (event_type IN (
                           'fast_path_answer',
                           'passive_answer',
                           'shadow_answer',
                           'triage_skip',
                           'judge_skip',
                           'throttled',
                           'deleted_before_reply',
                           'error'
                       )),
    chat_id            BIGINT,
    thread_id          BIGINT NOT NULL DEFAULT 0,
    trigger_message_id BIGINT,
    question_text      TEXT,
    answer_html        TEXT,
    cited_doc_ids      TEXT[] NOT NULL DEFAULT '{}',
    cited_section_ids  UUID[] NOT NULL DEFAULT '{}',
    scores             JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_usage        JSONB NOT NULL DEFAULT '{}'::jsonb,
    latency_ms         INTEGER,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_audit_log_created ON audit_log (created_at DESC);
CREATE INDEX idx_audit_log_chat ON audit_log (chat_id, created_at DESC);
```

### 3.2 Контракт постановки, дедупликации и захвата задач (`index_jobs`)

1. **Постановка и схлопывание (`syncer`):**
   Когда `syncer` обнаруживает изменённый документ (`new.content_hash != existing.content_hash` либо изменение метаданных/URL) или удаление:
   - Внутри **одной** транзакции:
     1. Делает upsert в `source_documents`, увеличивая `sync_version = source_documents.sync_version + 1` (или выставляя `is_deleted = TRUE, sync_version = sync_version + 1`).
     2. Схлопывает задачу в `index_jobs`:
        ```sql
        INSERT INTO index_jobs (doc_id, job_type, target_version, status, run_after)
        VALUES ($1, $2, $3, 'pending', NOW())
        ON CONFLICT (doc_id) WHERE status = 'pending'
        DO UPDATE SET
            job_type       = EXCLUDED.job_type,
            target_version = GREATEST(index_jobs.target_version, EXCLUDED.target_version),
            run_after      = NOW(),
            updated_at     = NOW();
        ```
   - Неизменившиеся документы (совпадают `content_hash`, `title`, `source_url`, `folder_path`, `is_deleted`) НЕ ДОЛЖНЫ увеличивать `sync_version` и ставить задачу в очередь.

2. **Захват задач и восстановление зависших блокировок (`indexer`):**
   Воркеры атомарно захватывают одну задачу через `FOR UPDATE SKIP LOCKED`, автоматически перехватывая зависшие задачи упавших воркеров старше `lease_timeout_seconds` (по умолчанию `600s`):
   ```sql
   WITH candidate AS (
       SELECT job_id
       FROM index_jobs
       WHERE (status = 'pending' AND run_after <= NOW())
          OR (status = 'processing' AND locked_at < NOW() - ($2 * INTERVAL '1 second'))
       ORDER BY created_at ASC
       FOR UPDATE SKIP LOCKED
       LIMIT 1
   )
   UPDATE index_jobs j
   SET status     = 'processing',
       locked_at  = NOW(),
       locked_by  = $1,
       attempts   = j.attempts + 1,
       updated_at = NOW()
   FROM candidate c
   WHERE j.job_id = c.job_id
   RETURNING j.*;
   ```

3. **Политика повторов и Dead-Letter (`indexer`):**
   - При временной ошибке и `attempts < max_attempts`: `status = 'pending'`, `locked_at = NULL`, экспоненциальная задержка `run_after = NOW() + (30 * POWER(2, attempts - 1)) * INTERVAL '1 second'`, `last_error = $err`.
   - При `attempts >= max_attempts`: `status = 'failed'`, `locked_at = NULL`, `last_error = $err`.
   - Важно: поскольку `uq_index_jobs_pending_doc` действует на `status = 'pending'`, если за время обработки задачи успела прийти новая `pending`-задача по тому же `doc_id`, возврат старой задачи в `pending` вызовет `UniqueViolation` — в этом случае старая задача просто удаляется (новая `pending`-задача уже несёт более высокий `target_version`).

### 3.3 Контракт ролей PostgreSQL с минимальными правами (Least-Privilege)

Все 3 прикладных сервиса ОБЯЗАНЫ подключаться к PostgreSQL под отдельными не-суперпользовательскими ролями, создаваемыми при инициализации БД (`/docker-entrypoint-initdb.d/002_roles_and_grants.sh` с паролями из `POSTGRES_SYNCER_PASSWORD`, `POSTGRES_INDEXER_PASSWORD`, `POSTGRES_BOT_PASSWORD`). Миграции применяются под владельцем БД (`POSTGRES_USER`).

```sql
-- Эталонная матрица GRANT (пароли подставляются из env при инициализации)
-- CREATE ROLE syncer_role  LOGIN PASSWORD '...';
-- CREATE ROLE indexer_role LOGIN PASSWORD '...';
-- CREATE ROLE bot_role     LOGIN PASSWORD '...';

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO syncer_role, indexer_role, bot_role;

-- 1. syncer_role: отвечает за запись в source_documents и постановку задач в index_jobs
GRANT SELECT, INSERT, UPDATE ON TABLE source_documents TO syncer_role;
GRANT SELECT, INSERT, UPDATE ON TABLE index_jobs TO syncer_role;
GRANT USAGE, SELECT ON SEQUENCE index_jobs_job_id_seq TO syncer_role;

-- 2. indexer_role: читает source_documents, обновляет ТОЛЬКО (indexed_version, updated_at),
--    управляет doc_sections и жизненным циклом index_jobs
GRANT SELECT ON TABLE source_documents TO indexer_role;
GRANT UPDATE (indexed_version, updated_at) ON TABLE source_documents TO indexer_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE doc_sections TO indexer_role;
GRANT SELECT, UPDATE, DELETE ON TABLE index_jobs TO indexer_role;

-- 3. bot_role: строго READ-ONLY на таблицах знаний; RW на состоянии бота; append-only на audit_log
GRANT SELECT ON TABLE source_documents, doc_sections TO bot_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE chat_messages, pending_questions, throttle_state TO bot_role;
GRANT SELECT, INSERT ON TABLE audit_log TO bot_role;
GRANT USAGE, SELECT ON SEQUENCE
    chat_messages_id_seq,
    pending_questions_id_seq,
    audit_log_id_seq
TO bot_role;
```

**Проверка изоляции:** интеграционные тесты ОБЯЗАНЫ проверять, что `bot_role` получает `InsufficientPrivilege` при попытке `UPDATE`/`DELETE` в `source_documents`, `doc_sections` и `audit_log`, а `indexer_role` — при попытке `UPDATE source_documents SET raw_content = ...`.

---

## 4. Контракт Qdrant (гибридный поиск и атомарное версионированное обновление)

Целевой движок: **Qdrant `v1.20.3`**, SDK **`qdrant-client>=1.20.0`**.

### 4.1 Именование коллекций (привязка к модели эмбеддингов)

Имя коллекции детерминированно вычисляется из `RoleModelConfig.embedding`, чтобы смена модели эмбеддингов никогда не смешивала несовместимые векторные пространства:

```text
kb_{embedding_slug}_d{dimensions}
```

- `embedding_slug`: имя `model` в нижнем регистре, любая последовательность символов вне `[a-z0-9]` заменяется на `_`, крайние `_` обрезаются, длина ограничивается 48 символами.
- Примеры:
  - `text-embedding-3-small` (1536d) -> `kb_text_embedding_3_small_d1536`
  - `bge-m3` (1024d) -> `kb_bge_m3_d1024`
  - `nomic-embed-text` (768d) -> `kb_nomic_embed_text_d768`

### 4.2 Конфигурация векторов (гибрид Dense + Sparse BM25)

```python
vectors_config = {
    "dense": VectorParams(
        size=embedding_cfg.dimensions,
        distance=Distance.COSINE,
    )
}
sparse_vectors_config = {
    "sparse": SparseVectorParams(
        modifier=Modifier.IDF,  # Серверное IDF-взвешивание Qdrant (в стиле BM25)
    )
}
```

- **Генерация sparse-векторов (чистый Python, ноль ML-зависимостей):** детерминированный sparse-вектор частот термов по токенам в нижнем регистре (русский + английский + разбиение идентификаторов кода по `_`, `-`, `/`, `.`, `:` и границам `camelCase`/`PascalCase` с сохранением целых идентификаторов), хэшированный (`blake2b` mod `2^31 - 1`) с сублинейным TF (`1 + ln(tf)`) в связке с серверным `Modifier.IDF` в Qdrant. Тяжёлые пакеты вроде `fastembed` не требуются. И `indexer`, и `tg-bot` ОБЯЗАНЫ вызывать одну и ту же общую функцию из `src/shared/qdrant_schema.py`.
- **Payload-индексы** (создаются сразу при создании коллекции):
  - `doc_id`: `PayloadSchemaType.KEYWORD`
  - `doc_version`: `PayloadSchemaType.INTEGER`
  - `section_id`: `PayloadSchemaType.KEYWORD`
  - `source_type`: `PayloadSchemaType.KEYWORD`
  - `doc_kind`: `PayloadSchemaType.KEYWORD`

### 4.3 Схема payload дочернего чанка (Child Chunk)

Каждая точка в Qdrant представляет один **дочерний чанк (Child Chunk)**, связанный со своей **родительской секцией (Parent Section)** в `doc_sections`:

| Поле | Тип | Индекс | Описание |
| --- | --- | --- | --- |
| `doc_id` | `str` | Да | Соответствует `source_documents.doc_id` |
| `doc_version` | `int` | Да | Индексируемая версия (`source_documents.sync_version`) |
| `section_id` | `str` (UUID) | Да | Ссылка на `doc_sections.section_id` (для Parent-расширения) |
| `source_type` | `str` | Да | `gdrive` \| `local_md` \| `web` |
| `doc_kind` | `str` | Да | `markdown` \| `code` |
| `title` | `str` | Нет | Заголовок документа |
| `folder_path` | `str` | Нет | Путь папок в источнике |
| `heading_path` | `list[str]` | Нет | Массив хлебных крошек заголовков раздела |
| `breadcrumb` | `str` | Нет | Отрисованный путь, напр. `Auth > OAuth2 > Token Refresh` |
| `source_url` | `str \| None` | Нет | URL документа |
| `section_url` | `str \| None` | Нет | Глубокая ссылка на раздел, если доступна |
| `chunk_index` | `int` | Нет | 0-based индекс чанка внутри секции |
| `chunk_text` | `str` | Нет | Текст дочернего чанка с префиксом хлебных крошек |
| `is_code_summary` | `bool` | Нет | `True` для LLM-описания файла исходного кода |
| `language` | `str \| None` | Нет | Язык программирования при `doc_kind == 'code'` |

- **Детерминированный Point ID:** `str(uuid5(NAMESPACE_URL, f"{doc_id}:v{doc_version}:{section_id}:{chunk_index}"))`.

### 4.4 Протокол атомарного версионированного обновления

Активный документ НИКОГДА не должен пропадать из поиска во время переиндексации, а падение воркера посередине задачи НИКОГДА не должно оставлять в поиске неполную или устаревшую версию.

**Последовательность Upsert (`job_type == 'upsert'`):**
1. Прочитать строку `source_documents` по `doc_id`. Если `is_deleted == True` — перейти к последовательности Delete. Пусть `v = source_documents.sync_version`. Если `source_documents.indexed_version >= v` — завершить задачу как `done` (no-op).
2. **Предобработка:** вырезать inline и reference-style base64-изображения (`data:image/...;base64,...` -> `[image omitted]`), не трогая блоки кода, нормализовать переносы строк.
3. **Чанкинг (Parent-Child):**
   - `doc_kind == 'markdown'`: разбиение по заголовкам `#`–`####` с сохранением иерархии `heading_path`. Целевой размер родительской секции ~800–1500 токенов (слишком большие секции делятся по границам абзацев/блоков без разрыва fenced-кода и с повторением шапки таблиц). Дочерние чанки ~250–400 токенов с перекрытием ~40 токенов, каждый начинается с контекстного префикса `[Документ: ... | Раздел: ... | Обновлён: ...]`.
   - `doc_kind == 'code'` (файлы 3–5 КБ): файл целиком (или разбиение по top-level объявлениям, если превышает `parent_max_tokens`) образует родительскую секцию. Через `TRIAGE_MODEL` генерируется сжатое семантическое описание (назначение, публичные символы, поведение, конфиг/env); оно сохраняется в `doc_sections.code_summary` и индексируется как дочерний чанк `chunk_index = 0` (`is_code_summary = True`), за которым идут чанки кода (`chunk_index >= 1`).
4. **Запись родителей:** в транзакции Postgres удалить возможные остатки от неудавшейся попытки для той же `(doc_id, v)` и вставить все новые строки `doc_sections`.
5. **Запись векторов (сначала новая версия):** посчитать dense + sparse векторы батчами и записать все точки `(doc_id, v)` в Qdrant с `wait=True`.
6. **Точка коммита (Commit Point):** обновить Postgres:
   ```sql
   UPDATE source_documents
   SET indexed_version = $2, updated_at = NOW()
   WHERE doc_id = $1 AND indexed_version < $2;
   ```
7. **Очистка старых версий (СТРОГО ПОСЛЕ точки коммита):**
   - Qdrant `delete` по фильтру: `doc_id == $1 AND doc_version < $2` (`wait=True`).
   - Postgres `DELETE FROM doc_sections WHERE doc_id = $1 AND doc_version < $2`.
8. Пометить `index_jobs.status = 'done'`, `locked_at = NULL`, `updated_at = NOW()`.

**Последовательность Delete (`job_type == 'delete'` или `source_documents.is_deleted == TRUE`):**
*(Предусловие: `syncer` выставляет `source_documents.is_deleted = TRUE` и увеличивает `sync_version` до постановки задачи `delete`. Источник истины — поле `source_documents.is_deleted`: если задача `delete` захвачена после того, как документ уже восстановили (`is_deleted == FALSE`), `indexer` НЕ ИМЕЕТ ПРАВА удалять восстановленный документ — вместо этого он выполняет Upsert, если `indexed_version < sync_version`, иначе закрывает устаревшую задачу.)*
1. Qdrant `delete` всех точек с `doc_id == $1` (`wait=True`).
2. Postgres `DELETE FROM doc_sections WHERE doc_id = $1`.
3. Обновить `source_documents SET indexed_version = GREATEST(indexed_version, $2), updated_at = NOW() WHERE doc_id = $1 AND is_deleted = TRUE` (использует только разрешённые `indexer_role` колонки и защищает от гонки с восстановлением).
4. Пометить `index_jobs.status = 'done'`.

**Консистентность чтения и шкала порога релевантности (`tg-bot`):**
1. Гибридный поиск выполняется через `qdrant_client.query_batch_points` за **1 HTTP round-trip**:
   - **Query 0 (гибридное ранжирование RRF):** `Prefetch(using="dense", limit=dense_top_k)` + `Prefetch(using="sparse", limit=sparse_top_k)`, объединённые через `FusionQuery(fusion=Fusion.RRF)` -> отранжированные `SearchHit` (`hit.score` = RRF-score).
   - **Query 1 (абсолютный семантический порог):** Top-1 `query_points(query=dense_vector, using="dense", limit=1, with_payload=False)` -> `top_dense_score` в абсолютной шкале косинусной близости `[-1.0, 1.0]` (на практике `[0.0, 1.0]`). *(Если sparse-вектор пуст, выполняется один dense-запрос, где `top_dense_score = hits[0].score`.)*
   - Возвращается `HybridSearchResult(hits, top_dense_score, top_rrf_score)`.
2. **Контракт порога `retrieval.min_retrieval_score` для Passive Retrieval-First фильтра:**
   - Поскольку RRF — чисто ранговая метрика (нерелевантная болтовня в чате всё равно получает ранг #1 и ненулевой RRF-score), `min_retrieval_score` **НИКОГДА не сравнивается с сырым RRF-score**.
   - При `retrieval.reranker_enabled == False`: фильтрация идёт по **`top_dense_score >= retrieval.min_retrieval_score`** (Cosine similarity `[-1.0, 1.0]`, порог по умолчанию `0.35`).
   - При `retrieval.reranker_enabled == True`: фильтрация идёт по **`top_reranker_score >= retrieval.min_retrieval_score`** (оценка cross-encoder в `[0.0, 1.0]`).
   - Это пороговое значение сохраняется в `pending_questions.top_retrieval_score`, а полная разбивка `{"dense": top_dense_score, "rrf": top_rrf_score, "reranker": top_reranker_score}` пишется в `audit_log.scores`.
3. Собрать уникальные `section_id` из `hits` с сохранением порядка RRF и загрузить родительские секции из Postgres:
   ```sql
   SELECT s.*, d.title, d.source_url, d.folder_path, d.doc_kind, d.language
   FROM doc_sections s
   JOIN source_documents d ON d.doc_id = s.doc_id
   WHERE s.section_id = ANY($1::uuid[])
     AND s.doc_version = d.indexed_version
     AND d.is_deleted = FALSE;
   ```
   Это гарантирует полное отсутствие дублей и устаревших версий, даже если поиск попал в окно между шагами 5 и 7 переиндексации.

---

## 5. Общие Python / Pydantic контракты (`src/shared/contracts.py`)

Модуль `src/shared/contracts.py` принадлежит Architect-Reviewer. Все сервисы импортируют канонические определения оттуда.

```python
from __future__ import annotations

import re
from collections.abc import AsyncIterator
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SourceType(StrEnum):
    GDRIVE = "gdrive"
    LOCAL_MD = "local_md"
    WEB = "web"


class DocKind(StrEnum):
    MARKDOWN = "markdown"
    CODE = "code"


class JobType(StrEnum):
    UPSERT = "upsert"
    DELETE = "delete"


class JobStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class PendingQuestionStatus(StrEnum):
    DEBOUNCING = "debouncing"
    WAITING_HUMAN = "waiting_human"
    JUDGING = "judging"
    ANSWERED = "answered"
    SHADOW_LOGGED = "shadow_logged"
    RESOLVED_BY_HUMAN = "resolved_by_human"
    SKIPPED = "skipped"
    DELETED = "deleted"
    EXPIRED = "expired"


class AuditEventType(StrEnum):
    FAST_PATH_ANSWER = "fast_path_answer"
    PASSIVE_ANSWER = "passive_answer"
    SHADOW_ANSWER = "shadow_answer"
    TRIAGE_SKIP = "triage_skip"
    JUDGE_SKIP = "judge_skip"
    THROTTLED = "throttled"
    DELETED_BEFORE_REPLY = "deleted_before_reply"
    ERROR = "error"


class GDriveAuthMode(StrEnum):
    SERVICE_ACCOUNT = "service_account"
    OAUTH2 = "oauth2"


class NormalizedDocument(BaseModel):
    """Канонический документ, возвращаемый любым плагином KnowledgeSource."""
    model_config = ConfigDict(frozen=True)

    source_type: SourceType
    external_id: str
    title: str
    raw_content: str
    content_hash: str                        # sha256 hex от нормализованного raw_content
    doc_kind: DocKind
    mime_type: str = "text/markdown"
    language: str | None = None
    folder_path: str = ""
    source_url: str | None = None
    source_modified_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        return f"{self.source_type.value}:{self.external_id}"


@runtime_checkable
class KnowledgeSource(Protocol):
    """Контракт подключаемого источника знаний (реализуется внутри syncer)."""

    @property
    def source_type(self) -> SourceType: ...

    def list_documents(self) -> AsyncIterator[NormalizedDocument]:
        """Асинхронно выдаёт все текущие активные документы источника.
        Удаления определяются syncer'ом путём сверки выданных doc_id с Postgres."""
        ...

    async def healthcheck(self) -> bool: ...


class SectionRecord(BaseModel):
    """Родительская секция, хранящаяся в таблице PostgreSQL doc_sections."""
    model_config = ConfigDict(frozen=True)

    section_id: UUID
    doc_id: str
    doc_version: int
    section_order: int
    heading_path: list[str] = Field(default_factory=list)
    heading_anchor: str | None = None
    section_url: str | None = None
    content: str
    code_summary: str | None = None
    token_count: int


class ChunkPayload(BaseModel):
    """Payload дочернего чанка, хранящегося в Qdrant."""
    model_config = ConfigDict(frozen=True)

    doc_id: str
    doc_version: int
    section_id: UUID
    source_type: SourceType
    doc_kind: DocKind
    title: str
    folder_path: str = ""
    heading_path: list[str] = Field(default_factory=list)
    breadcrumb: str
    source_url: str | None = None
    section_url: str | None = None
    chunk_index: int
    chunk_text: str
    is_code_summary: bool = False
    language: str | None = None


class IndexJob(BaseModel):
    """Типизированное представление строки index_jobs (общее для syncer и indexer)."""
    model_config = ConfigDict(frozen=True)

    job_id: int
    doc_id: str
    job_type: JobType
    target_version: int
    status: JobStatus
    attempts: int
    max_attempts: int
    run_after: datetime
    locked_at: datetime | None = None
    locked_by: str | None = None
    last_error: str | None = None
    created_at: datetime
    updated_at: datetime


class SearchHit(BaseModel):
    """Типизированный результат поиска дочернего чанка в Qdrant."""
    model_config = ConfigDict(frozen=True)

    point_id: str
    score: float
    payload: ChunkPayload


class HybridSearchResult(BaseModel):
    """Гибридное RRF-ранжирование + абсолютный Cosine-score для Retrieval-First фильтра."""
    model_config = ConfigDict(frozen=True)

    hits: list[SearchHit] = Field(default_factory=list)
    top_dense_score: float = 0.0             # Абсолютная косинусная близость [0..1]
    top_rrf_score: float = 0.0               # Максимальный RRF-score


class RetrievedContext(BaseModel):
    """Родительский контекст, передаваемый в промпты Triage / Answer."""
    model_config = ConfigDict(frozen=True)

    doc_id: str
    section_id: UUID
    title: str
    doc_kind: DocKind
    heading_path: list[str]
    source_url: str | None = None
    section_url: str | None = None
    content: str
    code_summary: str | None = None
    score: float


class TriageResult(BaseModel):
    """Структурированный ответ TRIAGE_MODEL на пассивное сообщение в чате."""
    model_config = ConfigDict(frozen=True)

    is_question: bool
    needs_kb: bool
    is_addressed_to_human_only: bool
    confidence: float = Field(ge=0.0, le=1.0)
    standalone_query: str = ""
    reason: str = ""


class JudgeResult(BaseModel):
    """Структурированный ответ TRIAGE_MODEL спустя 5 минут ожидания коллег."""
    model_config = ConfigDict(frozen=True)

    already_answered: bool
    answer_still_needed: bool
    actively_discussed: bool = False         # True, если коллеги прямо сейчас разбирают вопрос
    human_resolver_message_id: int | None = None
    reason: str = ""


class PendingQuestion(BaseModel):
    """Представление строки PostgreSQL pending_questions."""
    model_config = ConfigDict(frozen=True)

    id: int
    chat_id: int
    thread_id: int = 0
    trigger_message_id: int
    merged_message_ids: list[int] = Field(default_factory=list)
    user_id: int
    question_text: str
    status: PendingQuestionStatus
    top_retrieval_score: float | None = None
    retrieved_section_ids: list[UUID] = Field(default_factory=list)
    triage_confidence: float | None = None
    triage_reason: str | None = None
    debounce_until: datetime
    due_at: datetime
    expires_at: datetime | None = None
    snooze_count: int = 0
    bot_reply_message_id: int | None = None


class ModelEndpointConfig(BaseModel):
    """Настройка одной роли модели (облачные OpenAI-совместимые API и локальная Ollama)."""
    model_config = ConfigDict(frozen=True)

    provider: Literal["openai_compatible", "ollama"] = "openai_compatible"
    base_url: str
    api_key_env: str | None = None           # Имя env-переменной; None для локальной Ollama
    model: str
    dimensions: int | None = None            # Обязательно для роли embedding (коллекция и проверка длины)
    send_dimensions_param: bool = False      # Opt-in: передавать `dimensions=` в embeddings.create() (Matryoshka)
    num_ctx: int | None = None               # Явное окно контекста для Ollama (extra_body.options.num_ctx)
    temperature: float = 0.0
    timeout_s: float = 60.0
    max_retries: int = 3


class LocalMarkdownSourceConfig(BaseModel):
    """Конфигурация источника LocalMarkdownSource."""
    model_config = ConfigDict(frozen=True)

    type: Literal["local_md"] = "local_md"
    root_dir: str
    base_url: str | None = None
    ignore_patterns: list[str] | None = None
    max_markdown_bytes: int = Field(default=10_485_760, ge=1024)


class GDriveSourceConfig(BaseModel):
    """Конфигурация GoogleDriveSource с поддержкой Service Account и OAuth2."""
    model_config = ConfigDict(frozen=True)

    type: Literal["gdrive"] = "gdrive"
    auth_mode: GDriveAuthMode = GDriveAuthMode.SERVICE_ACCOUNT
    credentials_env: str = "GOOGLE_SERVICE_ACCOUNT_JSON"  # Путь к файлу ИЛИ inline JSON
    root_folder_ids: list[str] = Field(min_length=1)
    include_shared_drives: bool = True
    export_gdocs_as: Literal["text/markdown", "text/html"] = "text/markdown"


SourceConfig = Annotated[
    LocalMarkdownSourceConfig | GDriveSourceConfig,
    Field(discriminator="type"),
]


class RoleModelConfig(BaseModel):
    """Ролевая маршрутизация моделей LLM и эмбеддингов."""
    model_config = ConfigDict(frozen=True)

    embedding: ModelEndpointConfig
    triage: ModelEndpointConfig
    answer: ModelEndpointConfig
    reranker: ModelEndpointConfig | None = None

    @model_validator(mode="after")
    def _validate_embedding_dimensions(self) -> RoleModelConfig:
        if self.embedding.dimensions is None or self.embedding.dimensions <= 0:
            raise ValueError("embedding.dimensions must be a positive integer")
        return self

    def qdrant_collection_name(self) -> str:
        assert self.embedding.dimensions is not None
        slug = re.sub(r"[^a-z0-9]+", "_", self.embedding.model.lower()).strip("_")[:48]
        return f"kb_{slug}_d{self.embedding.dimensions}"
```

### 5.1 Поведенческие контракты Telegram-бота (`tg-bot`)

1. **Изоляция по топикам (Forum Topics):** все запросы к `chat_messages`, `pending_questions` и `throttle_state` изолируются по паре `(chat_id, thread_id)`, где `thread_id = message.message_thread_id or 0`.
2. **Быстрый путь — Fast Path (`@mention`, ответ на сообщение бота или личный чат):**
   - Обходит debouncer, triage, 5-минутное ожидание и (по умолчанию) пассивный троттлинг (сохраняя мягкий per-user антифлуд `fast_path_user_cooldown_seconds`).
   - Выполняет гибридный поиск -> расширение до родительских секций -> генерацию ответа через `ANSWER_MODEL` -> отправляет ответ reply-сообщением в формате Telegram HTML.
   - Учитывает `shadow_mode`: при `shadow_mode_affects_fast_path: false` (по умолчанию) прямой `@mention`/reply отвечает сразу, а пассивный путь ВСЕГДА пишет в `audit_log` (`shadow_logged`) и опционально в `shadow_chat_id`, не отправляя ничего в рабочий чат.
3. **Воронка пассивного 5-минутного наблюдателя (Passive Watcher):**
   - **Шаг 1 — Debouncer (`debounce_seconds`, по умолчанию `15s`):** подряд идущие сообщения одного автора в одном `(chat_id, thread_id)` склеиваются в единый батч (`merged_message_ids`, объединённый `question_text`, сдвиг `debounce_until`).
   - **Шаг 2 — Retrieval-First фильтр (без chat-вызова при отказе; embeddings могут расходовать квоту):** после дебаунса вызывается `hybrid_search`. Вычисляется пороговая оценка: `top_reranker_score` при `retrieval.reranker_enabled: true`, иначе `result.top_dense_score` (абсолютная косинусная близость — НИКОГДА не RRF!). Если `gating_score < retrieval.min_retrieval_score` или не нашлось активных `doc_sections`, задача помечается `skipped` и логируется `triage_skip` — **вызов Triage LLM не производится**.
   - **Шаг 3 — Triage LLM (`TRIAGE_MODEL`):** классификация `TriageResult` с учётом недавней истории топика. Переход в `waiting_human` (`due_at = created_at + passive_delay_seconds`) происходит ТОЛЬКО при `is_question and needs_kb and not is_addressed_to_human_only and confidence >= triage_min_confidence`.
   - **Шаг 4 — 5-минутный судья (`due_at <= NOW()`):** атомарный захват (`status = 'judging'`), загрузка всех сообщений в `(chat_id, thread_id)` после `trigger_message_id`, вызов `JudgeResult`. Если `already_answered or not answer_still_needed` — статус `resolved_by_human` и запись `judge_skip`. Если `actively_discussed` (или в топике идёт активный диалог) и `snooze_count < max_snoozes` и `now + snooze_seconds < expires_at` — атомарный инкремент `snooze_count` в БД и сдвиг `due_at` на `+snooze_seconds`.
   - **Шаг 5 — Двойной троттлинг:** проверяются ОБА лимита: `chat:{chat_id}:thread:{thread_id}` (кулдаун + почасовой лимит) И `user:{user_id}:chat:{chat_id}` (кулдаун). При срабатывании — статус `skipped` и запись `throttled`.
   - **Шаг 6 — Проверка актуальности контекста, ответ и отправка / Shadow Log:** повторно загружаются активные `doc_sections` для `retrieved_section_ids`. Если **хотя бы одна** сохранённая секция перестала быть активной (`len(active_sections) < len(unique_saved_ids)`, например, документ переиндексировался или удалился за 5 минут) — выполняется свежий `rag.retrieve(question_text)` с повторной проверкой `min_retrieval_score`. Затем генерируется HTML-ответ через `ANSWER_MODEL`. При `shadow_mode: true` ответ пишется в `audit_log(event_type='shadow_answer')`, статус становится `shadow_logged`, и при заданном `shadow_chat_id` (`TELEGRAM_SHADOW_CHAT_ID`) отправляется диагностическое превью в админ-чат. Иначе ответ публикуется reply-сообщением на `trigger_message_id`.
4. **Обработка удалённых сообщений:** если Telegram возвращает `TelegramBadRequest` о том, что целевое сообщение не найдено (`message to be replied not found` / `replied message not found`), бот НЕ публикует «осиротевший» ответ без привязки; строка `pending_questions` переводится в `deleted`, `chat_messages.is_deleted = TRUE`, в `audit_log` пишется `deleted_before_reply`.
5. **Контракт HTML-форматтера:**
   - Строго `ParseMode.HTML` (`<b>`, `<i>`, `<code>`, `<pre>`, `<a href="...">`). Весь недоверенный текст документов и пользователей экранируется через `html.escape(..., quote=True)`.
   - К каждому ответу автоматически прикрепляется компактный блок `Источники:` с кликабельной ссылкой `<a href="{section_url or source_url}">{title}</a>` и путём раздела (`Раздел A › Раздел B`) при наличии безопасного http(s) URL (или обычным названием + путём для локальных файлов без URL).
   - Длинные сообщения безопасно режутся ниже `max_answer_chars` (по умолчанию `3500`, с запасом до лимита Telegram 4096) с корректным закрытием и повторным открытием HTML-тегов.

---

## 6. Контракт `config.yaml`

Единственный поддерживаемый пример — [config.example.yaml](../../config.example.yaml).
Локальный `config.yaml` создаётся из него и игнорируется Git. Не копируйте старые примеры
моделей/порогов из исторических документов. Секреты передаются через окружение;
`load_config` не читает `.env` самостоятельно. Compose делает необходимую передачу.

## 7. Дополнения текущей реализации

- Прямые обращения, как и пассивный путь, используют абсолютный relevance gate. При отказе
  нет вызова ANSWER_MODEL и списка нерелевантных источников.
- Reply в корень топика не является обращением к боту. Явное упоминание и настоящий reply
  на содержательный ответ бота остаются прямыми обращениями.
- `retrieval.decompose_questions` (по умолчанию true), `max_subqueries` (4, допустимо 2–6)
  включают ограниченное планирование составных вопросов после исходного relevance gate.
  План содержит только поисковые запросы, не факты для ответа. Простые вопросы не тратят этот chat-вызов.
- Подзапросы векторизуются одним батчем, результаты объединяются с дедупликацией и общим
  бюджетом. При сбое планирования остаётся исходный поиск. Сам планировщик находится
  в `src/tg_bot/query_planner.py`, поля результата — в `src/tg_bot/rag.py`, не в общем DTO.
- Markdown-промпты — ресурсы своих пакетов; после правки нужны сборка и перезапуск сервиса.
  Детали в [prompts.md](../prompts.md).
- Буфер первых 15 секунд debounce находится в памяти. Уже принятое ожидание, snooze и TTL
  хранятся в PostgreSQL; полная crash-recovery всех состояний не подтверждена.
- Новая embedding-коллекция не означает автоматическую переиндексацию. Неизменённые документы
  от `make sync` не получат новые задания. Это известное ограничение, требующее явного reindex.

DDL v1.0 остаётся историческим baseline. Миграция 003 добавляет kb_id, RLS,
идентичности источников и составные внешние ключи. Новые гарантии — в
[описании нескольких БЗ](../knowledge-bases.md); коллекции и состояние бота
теперь разделены по БЗ. Реализованные и ещё не обеспеченные свойства перечислены
в [current-state.md](../current-state.md). Наличие нормы в baseline не доказывает её выполнение.

## Дополнение: MediaWiki и атрибуция версий

`type: web`, `adapter: mediawiki` — публичный API MediaWiki, namespace 0,
полный ограниченный инвентарь и пакетное получение фиксированных revision ID.
Миграция 004 добавляет необязательную `doc_sections.attribution`: лицензия и
ссылки принадлежат той же версии, что и индексированный текст. Они передаются
через RetrievedContext/Citation и показываются в блоке источников. Старые
корпуса не требуют пересчёта эмбеддингов. [Детали](../mediawiki.md).

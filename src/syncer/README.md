# syncer

Загрузка документов → `source_documents` и `index_jobs` в одной PostgreSQL-транзакции.
Точки входа: `python -m syncer` (периодически) и `python -m syncer --once` (один цикл).
Из корня проекта: `make up` / `make sync`; [общая инструкция](../../README.md).

- `sources/local_md.py`: Markdown и поддерживаемые расширения кода из `root_dir`.
- `sources/gdrive.py`: Google Docs, Markdown и поддерживаемые файлы кода; Service Account
  или OAuth2 authorized-user credentials; `auth_mode: public` — анонимные публичные папки. Это не универсальный PDF/Office-парсер.
- `repository.py`: upsert, версии, revival/deletion и постановка задач.
- `runner.py`: обход, сводки, согласование удалений; при ошибке перечисления оно пропускается.

Локальный corpus монтируется только в syncer, по умолчанию из `LOCAL_KB_DIR` в `/data/knowledge`.
API-ключей моделей, токена Telegram и Qdrant-ключа у syncer нет.
Google credentials при необходимости лежат в `secrets/gdrive/` и передаются только этому сервису.

Неизменённый активный документ не получает новую версию и не ставится на индексацию повторно.
`make sync` поэтому не заменяет reindex при смене embedding-модели.

`ignore_patterns` — собственные glob-правила, **не чтение `.gitignore`**. Не индексируйте
корень репозитория с `.env`, Freehand и приватными исходниками, полагаясь только на Git.
Для разных корней используйте разные `source_id`: идентичность — `(kb_id, type, source_id)`.
Не перекрывайте корни разных БЗ без исключений; см. [несколько БЗ](../../docs/knowledge-bases.md).

Настройки и пример Drive — в [config.example.yaml](../../config.example.yaml).
Проверка в текущем пилоте выполнялась на local_md; внешние Drive-сценарии требуют отдельного теста.

Публичный Drive использует ограниченный HTML-список без аккаунта и API-ключа.
Он не является авторитетным инвентарём: автоматические удаления отключены.
Ограничения, лимиты и настройка — [public Drive](../../docs/google-drive.md).

`mediawiki.py` — публичный API MediaWiki, пространство 0, пакетные фиксированные
ревизии, проверка robots/лицензии и кэш; [ограничения](../../docs/mediawiki.md).

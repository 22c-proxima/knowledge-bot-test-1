# tg_bot

Telegram-приложение и RAG. Точка входа: `python -m tg_bot`.
Операционный запуск: `make bot` из [корня проекта](../../README.md).
Конфигурация — `telegram.*`, `retrieval.*`, модельные роли в `config.yaml`; секреты — окружение.

## Потоки

- `handlers.py`: allowlist всех чатов, сохранение сообщений, direct/reply, правки текста,
  безопасная отправка в тот же топик. Корень Forum Topic не равен reply боту.
- `debouncer.py`: краткий буфер реплик по `(chat_id, thread_id, user_id)` в памяти.
- `rag.py`: гибридный поиск, активные родители, единый relevance gate, бюджет контекста,
  генерация и метаданные цитат.
- `query_planner.py`: распознавание явной составности и схема ограниченного плана поиска.
- `watcher.py`: triage, ожидание, Judge, snooze/TTL, throttle и публикация/shadow.
- `repository.py`: SELECT по БЗ и RW по состоянию бота; append-only аудит средствами PG grants.
- `formatter.py`: преобразование Markdown в безопасный Telegram HTML и разбиение сообщений.
- `prompt_templates/` и `prompts.py`: статические инструкции и сборка динамического контекста.

## Важные дефолты

`allowed_chat_ids: []` запрещает все входящие чаты, включая ЛС.
`shadow_mode: true` не выключает direct при `shadow_mode_affects_fast_path: false`.
`TELEGRAM_SHADOW_CHAT_ID` — адрес превью, не allowlist и не переключатель доступа.
Пассивное ожидание по умолчанию 300 секунд начинается после принятия triage,
а не гарантированно после любого сообщения.

При нерелевантном прямом запросе ответ короткий и без вызова ANSWER_MODEL.
У релевантного составного запроса может быть дополнительный вызов TRIAGE_MODEL для плана.
Получение вектора запроса обращается к embedding API даже при дальнейшем отказе.

## Диагностика

```bash
python scripts/compose.py logs --tail 30 tg-bot
make check-index  # только для демо-корпуса Солнечной системы
```

Из установленного окружения bot, в сети Compose:

```bash
python -m tg_bot.check_index --generate
```

Это read-only проверка индекса, не запуск polling; она не отправляет сообщения в Telegram.
Тесты — в [tests](../../tests/), правила редактирования промптов — в [docs/prompts.md](../../docs/prompts.md).

Нет документных ACL, гарантии exactly-once отправки и полной проверки всех сценариев рестарта.
Qdrant-ключ пока общий с indexer. Другие ограничения — в [current-state.md](../../docs/current-state.md).

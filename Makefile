.PHONY: help install config system-update

.DEFAULT_GOAL := help

# === Справка ===
help: ## Показать доступные команды
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

PYTHON ?= python

install: ## Установить зависимости и создать недостающие конфиги из шаблонов
	$(PYTHON) scripts/install.py

config: ## Создать недостающие конфиги и показать поля для заполнения, без установки
	$(PYTHON) scripts/install.py --config-only

system-update: ## Обновить системные apt-пакеты devcontainer (отдельно от установки проекта)
	sudo apt update && sudo apt upgrade -y

COMPOSE = $(PYTHON) scripts/compose.py

.PHONY: build up migrate test-isolation status logs sync check-index bot stop

build: ## Собрать три прикладных сервиса с зафиксированными зависимостями
	$(COMPOSE) build syncer indexer tg-bot

migrate: ## Остановить приложения, сделать резервную копию и перенести БЗ без переиндексации
	$(PYTHON) scripts/migrate.py

up: ## Запустить хранилища, синхронизацию и индексатор, без Telegram
	$(COMPOSE) up -d --wait postgres qdrant
	$(MAKE) migrate
	$(COMPOSE) up -d syncer indexer

test-isolation: ## Проверить изоляцию на временных PostgreSQL/Qdrant без рабочих данных
	$(PYTHON) scripts/test_isolation.py

status: ## Показать состояние сервисов
	$(COMPOSE) ps

logs: ## Показать последние логи синхронизации и индексации
	$(COMPOSE) logs --tail 50 syncer indexer

sync: ## Синхронизировать документы сейчас, не ожидая следующего цикла
	$(COMPOSE) run --rm --no-deps syncer --once

check-index: ## Проверить поиск по корпусу Солнечной системы, без Telegram
	$(COMPOSE) run --rm --no-deps --entrypoint python tg-bot -m tg_bot.check_index

bot: ## Запустить Telegram-бота с текущими настройками публикации
	$(MAKE) up
	$(COMPOSE) up -d tg-bot

stop: ## Остановить сервисы, сохранив данные в Docker-томах
	$(COMPOSE) stop

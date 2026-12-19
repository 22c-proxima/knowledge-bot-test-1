"""Prepare local configs and install the locked project environment without sudo.

Existing .env/config.yaml files are never rewritten. A missing uv is bootstrapped
in a separate user-cache virtualenv, not into system Python or the project venv.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ((".env.example", ".env", 0o600), ("config.example.yaml", "config.yaml", 0o644))
PLACEHOLDERS = ("replace", "change_me", "your_api_key", "your_token")
ENV_LINE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")


def prepare_configs(root: Path) -> list[str]:
    """Create missing files exclusively; never truncate or refresh an existing config."""
    created = []
    for template, name, mode in CONFIGS:
        destination = root / name
        if destination.is_file():
            print(f"Сохранён существующий {name}; содержимое не изменялось.")
            continue
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"{name}: ожидается файл, проверьте путь или ссылку")
        content = (root / template).read_bytes()
        try:
            fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        except FileExistsError:
            if not destination.is_file():
                raise ValueError(f"{name}: путь появился, но не является файлом") from None
            print(f"Сохранён существующий {name}; содержимое не изменялось.")
            continue
        with os.fdopen(fd, "wb") as output:
            output.write(content)
        created.append(name)
        print(f"Создан {name} из {template}. Это шаблон, а не готовая конфигурация.")
    for directory in ("data/knowledge", "secrets/gdrive"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    return created


def explain_configuration(root: Path) -> None:
    """Print field names and guidance, never secret values or whole config contents."""
    fields = []
    for line in (root / ".env").read_text(encoding="utf-8").splitlines():
        match = ENV_LINE.fullmatch(line)
        if match and any(marker in match[2].casefold() for marker in PLACEHOLDERS):
            fields.append(match[1])
    if fields:
        print("Найдены плейсхолдеры в .env: " + ", ".join(fields))
    print(
        "\nПеред запуском сервисов проверьте:\n"
        "  .env:\n"
        "    POSTGRES_PASSWORD и POSTGRES_{SYNCER,INDEXER,BOT}_PASSWORD —\n"
        "      разные случайные пароли;\n"
        "    QDRANT_API_KEY — случайный ключ доступа к Qdrant;\n"
        "    TELEGRAM_BOT_TOKEN — реальный токен BotFather;\n"
        "    EMBEDDING_API_KEY, TRIAGE_API_KEY, ANSWER_API_KEY — ключи выбранного провайдера.\n"
        "      Для примера с OpenRouter можно использовать один ключ во всех трёх полях.\n"
        "      При локальной Ollama ключи могут не требоваться — сверяйте конфигурацию ролей.\n"
        "    LOCAL_KB_DIR / CONFIG_FILE — при необходимости свои пути.\n"
        "  config.yaml:\n"
        "    telegram.allowed_chat_ids — ID разрешённых чатов; [] запрещает все чаты, включая ЛС;\n"
        "    telegram.bindings — явная привязка чата/темы к knowledge_bases; без неё поиска нет;\n"
        "    llm.* — реальные model/base_url, для embeddings ещё и верная dimensions;\n"
        "    sources.enabled — источник документов.\n"
        "  TELEGRAM_SHADOW_CHAT_ID — только необязательный адрес превью, не allowlist.\n"
        "  Не публикуйте .env и не заменяйте пароли уже работающей БД без отдельной ротации.\n"
        "Это проверка наличия файлов и подсказка, не проверка действительности токенов.\n"
    )


def venv_executable(directory: Path, name: str) -> Path:
    return (
        directory
        / ("Scripts" if os.name == "nt" else "bin")
        / (f"{name}.exe" if os.name == "nt" else name)
    )


def ensure_uv() -> str:
    installed = shutil.which("uv")
    if installed:
        return installed
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    environment = cache / "knowledge-bot" / "bootstrap-uv"
    uv = venv_executable(environment, "uv")
    if uv.is_file():
        return str(uv)
    print(
        "uv не найден; устанавливаю его в отдельное окружение пользовательского кэша.", flush=True
    )
    subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
    python = venv_executable(environment, "python")
    subprocess.run(
        [str(python), "-m", "pip", "install", "--disable-pip-version-check", "uv"], check=True
    )
    if not uv.is_file():
        raise RuntimeError("Установка uv завершилась без исполняемого файла")
    return str(uv)


def install_dependencies(root: Path) -> None:
    uv = ensure_uv()
    print("Устанавливаю зависимости bot/syncer/indexer/dev в .venv по uv.lock.", flush=True)
    subprocess.run([uv, "sync", "--locked", "--all-extras"], cwd=root, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-only", action="store_true", help="Только файлы и подсказки, без установки"
    )
    args = parser.parse_args()
    try:
        prepare_configs(ROOT)
        explain_configuration(ROOT)
        if not args.config_only:
            install_dependencies(ROOT)
            print(
                "Зависимости установлены. Установка не запускает Docker-сервисы или Telegram-бота."
            )
        return 0
    except subprocess.CalledProcessError as error:
        print(f"Установка не завершена: процесс вернул код {error.returncode}.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Ошибка подготовки проекта: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

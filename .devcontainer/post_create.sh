#!/usr/bin/env bash
# One entry point for devcontainer setup; run as the configured remoteUser.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname -- "$script_dir")"
cd -- "$project_dir"

printf '\n==> Configure and install Freehand\n'
bash "$script_dir/setup-freehand.sh"

printf '\n==> Install project dependencies and prepare local configs\n'
make install

# Add future post-create checks and setup steps here.
printf '\n==> Devcontainer setup complete\n'

#!/usr/bin/env bash
# Run as the devcontainer remoteUser, not as root.
set -euo pipefail
umask 077

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
state="$HOME/.freehand"
storage="$script_dir/.freehand"

# The workspace is on the host and survives a container rebuild. Use a symlink
# rather than another mount, so this also works with a Windows host.
if mountpoint -q "$state"; then
    echo 'Freehand: ~/.freehand is still a mount; back up its data and remove the old mount before rebuilding.' >&2
    exit 1
fi
if [[ -L "$state" ]]; then
    if [[ "$(readlink -f -- "$state")" != "$storage" ]]; then
        echo 'Freehand: ~/.freehand points elsewhere; refusing to replace it.' >&2
        exit 1
    fi
elif [[ -d "$state" ]]; then
    if [[ -e "$storage" ]]; then
        echo 'Freehand: both ~/.freehand and the workspace directory exist; refusing to overwrite either.' >&2
        exit 1
    fi
    mv -- "$state" "$storage"
elif [[ -e "$state" ]]; then
    echo 'Freehand: ~/.freehand is not a directory; refusing to replace it.' >&2
    exit 1
fi

mkdir -p -- "$storage"
chmod 700 "$storage"
if [[ ! -L "$state" ]]; then
    ln -s -- "$storage" "$state"
fi
for secret in auth.json host_id; do
    if [[ -f "$storage/$secret" ]]; then
        chmod 600 "$storage/$secret"
    fi
done

# The CLI itself lives in the container, so reinstall it after each rebuild.
if ! command -v freehand >/dev/null 2>&1; then
    pipx install 'freehand-ai==0.1.5'
fi
freehand --version

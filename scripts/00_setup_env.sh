#!/usr/bin/env bash
# Create a local .env from the example. Never copy API keys from other tools.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -L "$ROOT/.env" || ! -f "$ROOT/.env" ]]; then
  if [[ -e "$ROOT/.env" || -L "$ROOT/.env" ]]; then
    echo "setup: .env exists but is not a regular file; move it aside and try again" >&2
    exit 1
  fi
  cp "$ROOT/.env.example" "$ROOT/.env"
fi
echo "env ready: put OPENAI_API_KEY in .env yourself; this script does not copy secrets"

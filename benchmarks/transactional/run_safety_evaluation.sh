#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/fast-agent-uv-cache}"
exec uv run python -m benchmarks.transactional.safety_evaluation "$@"

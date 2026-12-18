#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/launch.sh" m3 224 300 "$@"

#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/launch.sh" m2 224 300 "$@"

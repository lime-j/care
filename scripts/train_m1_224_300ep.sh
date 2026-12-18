#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/launch.sh" m1 224 300 "$@"

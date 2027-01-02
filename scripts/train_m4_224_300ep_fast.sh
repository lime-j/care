#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/launch_fast.sh" m4 224 300 8 0.00275 "$@"

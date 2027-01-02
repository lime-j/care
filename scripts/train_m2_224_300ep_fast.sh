#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/launch_fast.sh" m2 224 300 4 0.00275 "$@"

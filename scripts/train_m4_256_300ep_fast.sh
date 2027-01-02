#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/launch_fast.sh" m4 256 300 8 0.0025 "$@"

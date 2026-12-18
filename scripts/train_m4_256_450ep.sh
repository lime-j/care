#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/launch.sh" m4 256 450 "$@"

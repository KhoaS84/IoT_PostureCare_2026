#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIRECTION=dir2_align POSE="${POSE:-full}" FPS="${FPS:-12}" bash "$DIR/start_server.sh"

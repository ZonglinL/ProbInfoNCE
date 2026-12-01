#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python}" -m probinfonce.train --dataset vigor --split cross "$@"

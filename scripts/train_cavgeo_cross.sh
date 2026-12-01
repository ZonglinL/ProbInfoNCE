#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python}" -m probinfonce.train --dataset cavgeo --split cross "$@"

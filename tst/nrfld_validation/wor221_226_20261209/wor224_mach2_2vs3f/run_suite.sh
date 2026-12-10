#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bash "$here/run_plm_local.sh" 256
bash "$here/run_plm_local.sh" 512

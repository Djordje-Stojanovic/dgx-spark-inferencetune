#!/bin/bash
# spark-vllm-docker mod entry point. The launcher copies this folder into the container and
# runs ./run.sh with no arguments. install.sh puts patches/ next to this file.
set -euo pipefail
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches/apply.sh"

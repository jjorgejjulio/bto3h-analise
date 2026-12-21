#!/bin/bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! command -v lb-conda >/dev/null 2>&1; then
    source /cvmfs/lhcb.cern.ch/lib/LbEnv
fi
exec lb-conda default python "$HERE/submit.py" "$@"
